import os
import re
import sys
import math
import json
import time
import random
import shutil
import requests
import chess
import chess.pgn
import chess.engine
import pandas as pd
from tqdm import tqdm


# ==============================================================================
# CONFIGURATION
# ==============================================================================

REF_DIR = "data/reference"

PGN_FILES = {
    "blitz": os.path.join(REF_DIR, "baseline_blitz_5k.pgn"),
    "rapid": os.path.join(REF_DIR, "baseline_rapid_5k.pgn"),
}

OUT_JSON = os.path.join(REF_DIR, "baseline_stats.json")

TARGET_PER_SPEED = 5000     # 5000 blitz + 5000 rapid = 10,000 total games
MIN_BASELINE_ELO = 1501     # exclude default 1500 provisional/brand-new accounts
MAX_GAMES_PER_USER = 50     # sample across 100+ distinct players per speed
NODE_LIMIT = 12000          # lightweight 12k-node single-pass review
CP_LOSS_CAP = 150.0         # cap per-move cp loss to match risk scoring
MIN_CV_MOVES = 25           # minimum moves per player to compute baseline time_cv

API_BASE = "https://lichess.org/api"


def _read_env_value(key: str, env_path: str) -> str:
    """Read a single key from a .env file, handling BOM, export prefix, quotes, and inline comments."""
    if not os.path.exists(env_path):
        return ""
    with open(env_path, "r", encoding="utf-8-sig") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" not in line:
                continue
            k, val = line.split("=", 1)
            if k.strip() != key:
                continue
            val = val.strip()
            if val and val[0] in ('"', "'"):
                quote = val[0]
                end = val.find(quote, 1)
                val = val[1:end] if end != -1 else val[1:]
            else:
                val = val.split("#", 1)[0].strip()
            return val.strip()
    return ""


def resolve_stockfish_path(
    env_path: str | None = None,
    base_dir: str | None = None,
    platform: str | None = None,
) -> str:
    """Locate the Stockfish executable across Windows, macOS, and Linux."""
    project_root = base_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dot_env = env_path or os.path.join(project_root, ".env")
    plat = platform or sys.platform

    # 1. Explicit configuration via environment variable or .env
    configured = os.getenv("STOCKFISH_PATH", "").strip().strip('"').strip("'")
    if not configured:
        configured = _read_env_value("STOCKFISH_PATH", dot_env)

    if configured:
        expanded = os.path.expanduser(configured)
        candidate = expanded if os.path.isabs(expanded) else os.path.join(project_root, expanded)
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
        raise FileNotFoundError(
            f"Configured STOCKFISH_PATH not found: {candidate}. "
            "Update STOCKFISH_PATH in your environment or .env file."
        )

    # 2. Project-local stockfish/ directory
    searched = []
    local_names = ("stockfish.exe", "stockfish") if plat.startswith("win") else ("stockfish",)
    for name in local_names:
        local_path = os.path.join(project_root, "stockfish", name)
        searched.append(local_path)
        if os.path.isfile(local_path):
            return os.path.abspath(local_path)

    # 3. System PATH lookup
    which_names = ("stockfish.exe", "stockfish") if plat.startswith("win") else ("stockfish",)
    for name in which_names:
        found = shutil.which(name)
        if found and os.path.isfile(found):
            return os.path.abspath(found)

    # 4. Common Unix / macOS install locations
    if plat == "darwin":
        os_candidates = ("/opt/homebrew/bin/stockfish", "/usr/local/bin/stockfish")
    elif not plat.startswith("win"):
        os_candidates = ("/usr/games/stockfish", "/usr/local/bin/stockfish", "/usr/bin/stockfish")
    else:
        os_candidates = ()

    for path in os_candidates:
        searched.append(path)
        if os.path.isfile(path):
            return os.path.abspath(path)

    raise FileNotFoundError(
        "Stockfish executable not found. Searched: "
        + ", ".join(searched)
        + " and system PATH. "
        "Set STOCKFISH_PATH in your environment or .env file, or place the binary in the project's stockfish/ folder."
    )


def load_lichess_token(env_path: str | None = None) -> str:
    """Read LICHESS_TOKEN from environment or project-root .env file."""
    token = os.getenv("LICHESS_TOKEN", "").strip().strip('"').strip("'")
    if token:
        return token

    if env_path is None:
        env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")

    if not os.path.exists(env_path):
        return ""

    with open(env_path, "r", encoding="utf-8-sig") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() != "LICHESS_TOKEN":
                continue
            val = val.strip()
            if val and val[0] in ('"', "'"):
                quote = val[0]
                end = val.find(quote, 1)
                val = val[1:end] if end != -1 else val[1:]
            else:
                val = val.split("#", 1)[0].strip()
            return val.strip()
    return ""


LICHESS_TOKEN = load_lichess_token()
HEADERS = {
    "User-Agent": "ChessFairPlayResearch/1.0 (https://github.com/TotoPalacios/chess-fraud-detection)",
    **({"Authorization": f"Bearer {LICHESS_TOKEN}"} if LICHESS_TOKEN else {}),
}

os.makedirs(REF_DIR, exist_ok=True)

CLK_REGEX = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")
ELO_TAG_REGEX = re.compile(r'\[(WhiteElo|BlackElo)\s+"(\d+)"\]')
EXCLUDED_TITLES = {"BOT", "GM", "IM", "WGM"}


# ==============================================================================
# 1. PGN UTILITIES
# ==============================================================================

def count_pgn_games(pgn_path: str) -> tuple[int, set]:
    """count complete saved games and collect lichess game ids."""
    count = 0
    seen_ids = set()

    if not os.path.exists(pgn_path):
        return count, seen_ids

    with open(pgn_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith('[Site "'):
                match = re.search(r'\[Site\s+"([^"]+)"\]', line)
                if match:
                    seen_ids.add(match.group(1))
                    count += 1

    return count, seen_ids


def validate_pgn_game(game_text: str) -> str | None:
    """validate a pgn game against clock, elo, and non-bot/non-gm requirements."""
    if "[%clk" not in game_text:
        return None

    for title in EXCLUDED_TITLES:
        if f'Title "{title}"' in game_text:
            return None

    site_match = re.search(r'\[Site\s+"([^"]+)"\]', game_text)
    if not site_match:
        return None

    elos = [int(match[1]) for match in ELO_TAG_REGEX.findall(game_text)]
    if len(elos) != 2 or min(elos) < MIN_BASELINE_ELO:
        return None

    return site_match.group(1)


def iter_pgn_games(response):
    """yield complete pgn games from a streamed response."""
    buffer = []
    in_movetext = False

    for line in response.iter_lines(decode_unicode=True):
        if line is None:
            continue
        if isinstance(line, bytes):
            line = line.decode("utf-8", errors="replace")

        if line.strip():
            buffer.append(line)
            if not line.startswith("["):
                in_movetext = True
        elif in_movetext and buffer:
            yield "\n".join(buffer) + "\n\n"
            buffer = []
            in_movetext = False

    if buffer and in_movetext:
        yield "\n".join(buffer) + "\n\n"


# ==============================================================================
# 2. API REQUEST HANDLING
# ==============================================================================

def api_get(url: str, params=None, headers=None, stream: bool = False):
    """execute get request with retry and rate-limit handling."""
    merged_headers = {**HEADERS, **(headers or {})}
    for attempt in range(6):
        try:
            response = requests.get(
                url,
                params=params,
                headers=merged_headers,
                stream=stream,
                timeout=(10, 60)
            )

            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                try:
                    wait = max(5, int(retry_after))
                except (TypeError, ValueError):
                    wait = min(60, 5 * (attempt + 1))

                response.close()
                print(f"\n[RATE LIMIT] Waiting {wait}s...")
                time.sleep(wait)
                continue

            if response.status_code in (500, 502, 503, 504):
                response.close()
                time.sleep(min(30, 3 * (attempt + 1)))
                continue

            response.raise_for_status()
            return response

        except requests.RequestException as e:
            if attempt == 5:
                print(f"\n[API ERROR] {type(e).__name__}: {e}")
                return None
            time.sleep(2 ** attempt)

    return None


# ==============================================================================
# 3. CANDIDATE COLLECTION
# ==============================================================================

def collect_candidate_users(tourney_ids: list[str], speed: str) -> list[str]:
    """collect players from tournament standings and speed leaderboards."""
    candidates = []
    seen_users = set()

    def add_user(username: str):
        if username and username not in seen_users:
            seen_users.add(username)
            candidates.append(username)

    # tournament participants
    for tid in tourney_ids:
        response = api_get(f"{API_BASE}/tournament/{tid}/results", params={"nb": 300})
        if response is None:
            continue

        try:
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                if isinstance(line, bytes):
                    line = line.decode("utf-8", errors="replace")
                try:
                    player = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if player.get("rating", 0) >= MIN_BASELINE_ELO:
                    add_user(player.get("username"))
        finally:
            response.close()

        time.sleep(1.1)

    # top active players for the requested speed
    response = api_get(
        f"{API_BASE}/player/top/200/{speed}",
        headers={"Accept": "application/json"}
    )
    if response is not None:
        try:
            for player in response.json().get("users", []):
                rating = player.get("perfs", {}).get(speed, {}).get("rating", 0)
                if rating >= MIN_BASELINE_ELO:
                    add_user(player.get("username"))
        except (ValueError, AttributeError) as e:
            print(f"[TOP PLAYERS ERROR] {e}")
        finally:
            response.close()

    random.Random(42).shuffle(candidates)
    print(f"[*] {speed.upper()}: {len(candidates):,} candidate players.")
    return candidates


# ==============================================================================
# 4. USER GAME DOWNLOAD
# ==============================================================================

def download_user_games(username: str, speed: str, out_f, seen_game_ids: set, current_count: int, pbar) -> int:
    """download eligible games from an individual player."""
    if current_count >= TARGET_PER_SPEED:
        return current_count

    response = api_get(
        f"{API_BASE}/games/user/{username}",
        params={
            "max": MAX_GAMES_PER_USER,
            "perfType": speed,
            "clocks": "true",
            "evals": "false",
            "opening": "false",
            "rated": "true"
        },
        headers={"Accept": "application/x-chess-pgn"},
        stream=True
    )
    if response is None:
        return current_count

    try:
        for game_text in iter_pgn_games(response):
            if current_count >= TARGET_PER_SPEED:
                break

            gid = validate_pgn_game(game_text)
            if gid is None or gid in seen_game_ids:
                continue

            seen_game_ids.add(gid)
            out_f.write(game_text)
            out_f.flush()
            current_count += 1
            pbar.update(1)
    except requests.RequestException as e:
        print(f"\n[STREAM ERROR] {username}: {e}")
    finally:
        response.close()

    return current_count


# ==============================================================================
# 5. SPEED DOWNLOAD
# ==============================================================================

def download_single_speed(speed: str, tourney_ids: list[str]) -> int:
    """download up to 5000 games for one time control."""
    pgn_path = PGN_FILES[speed]
    if "--force" in sys.argv and os.path.exists(pgn_path):
        os.remove(pgn_path)

    count, seen_game_ids = count_pgn_games(pgn_path)
    if count >= TARGET_PER_SPEED:
        print(f"[*] {speed.upper()} already complete: {count:,}/{TARGET_PER_SPEED:,}.")
        return count

    pbar = tqdm(total=TARGET_PER_SPEED, initial=count, desc=f"Downloading {speed:<5}", unit="games")
    print(f"\n[*] Starting {speed.upper()}: {count:,}/{TARGET_PER_SPEED:,}.")

    # phase a: tournament games
    with open(pgn_path, "a", encoding="utf-8") as out_f:
        for tid in tourney_ids:
            if count >= TARGET_PER_SPEED:
                break

            response = api_get(
                f"{API_BASE}/tournament/{tid}/games",
                params={"clocks": "true", "evals": "false", "opening": "false"},
                headers={"Accept": "application/x-chess-pgn"},
                stream=True
            )
            if response is None:
                continue

            try:
                for game_text in iter_pgn_games(response):
                    if count >= TARGET_PER_SPEED:
                        break

                    gid = validate_pgn_game(game_text)
                    if gid is None or gid in seen_game_ids:
                        continue

                    seen_game_ids.add(gid)
                    out_f.write(game_text)
                    out_f.flush()
                    count += 1
                    pbar.update(1)
            except requests.RequestException as e:
                print(f"\n[TOURNAMENT ERROR] {tid}: {e}")
            finally:
                response.close()

            time.sleep(1.1)

    # phase b: player game exports
    if count < TARGET_PER_SPEED:
        print(f"\n[*] Tournament phase finished: {count:,}/{TARGET_PER_SPEED:,}.")
        candidates = collect_candidate_users(tourney_ids, speed)

        with open(pgn_path, "a", encoding="utf-8") as out_f:
            for index, username in enumerate(candidates, start=1):
                if count >= TARGET_PER_SPEED:
                    break

                count = download_user_games(
                    username=username,
                    speed=speed,
                    out_f=out_f,
                    seen_game_ids=seen_game_ids,
                    current_count=count,
                    pbar=pbar
                )

                if index % 25 == 0:
                    print(f"\n[PROGRESS] {speed.upper()}: {count:,}/{TARGET_PER_SPEED:,} | Players: {index:,}/{len(candidates):,}")

                time.sleep(1.1)

    pbar.close()

    if count >= TARGET_PER_SPEED:
        print(f"\n[OK] {speed.upper()} COMPLETE: {count:,} games.")
    else:
        print(f"\n[WARNING] {speed.upper()} incomplete: {count:,}/{TARGET_PER_SPEED:,}.")

    return count


# ==============================================================================
# 6. DOWNLOAD BOTH SPEEDS
# ==============================================================================

def download_all_speeds() -> int:
    """retrieve tournament metadata and download both datasets."""
    if "--force" not in sys.argv:
        b_count, _ = count_pgn_games(PGN_FILES["blitz"])
        r_count, _ = count_pgn_games(PGN_FILES["rapid"])
        if b_count >= TARGET_PER_SPEED and r_count >= TARGET_PER_SPEED:
            print(f"[*] Both datasets complete: {b_count + r_count:,} games.")
            return b_count + r_count

    print("[*] Fetching Lichess tournament metadata...")
    response = api_get(f"{API_BASE}/tournament", headers={"Accept": "application/json"})
    if response is None:
        raise RuntimeError("Unable to retrieve tournament metadata.")

    try:
        data = response.json()
    finally:
        response.close()

    all_tourneys = data.get("finished", []) + data.get("started", [])
    tourneys_by_speed = {"blitz": [], "rapid": []}

    for tournament in all_tourneys:
        speed = (tournament.get("perf") or {}).get("key")
        if speed not in tourneys_by_speed:
            continue

        max_rating = (tournament.get("maxRating") or {}).get("rating", 9999)
        if max_rating >= MIN_BASELINE_ELO:
            tourneys_by_speed[speed].append(tournament["id"])

    print(f"[*] Found {len(tourneys_by_speed['blitz']):,} Blitz and {len(tourneys_by_speed['rapid']):,} Rapid tournaments.")

    total_blitz = download_single_speed("blitz", tourneys_by_speed["blitz"])
    total_rapid = download_single_speed("rapid", tourneys_by_speed["rapid"])
    total_saved = total_blitz + total_rapid

    print("\n" + "=" * 55)
    print(f"BLITZ: {total_blitz:,}/{TARGET_PER_SPEED:,}")
    print(f"RAPID: {total_rapid:,}/{TARGET_PER_SPEED:,}")
    print(f"TOTAL: {total_saved:,}/{TARGET_PER_SPEED * 2:,}")
    print("=" * 55)

    return total_saved


# ==============================================================================
# 7. STOCKFISH UTILITIES
# ==============================================================================

def parse_clock(comment: str) -> float | None:
    """extract remaining seconds from [%clk h:mm:ss] pgn annotation."""
    match = CLK_REGEX.search(comment)
    if not match:
        return None
    h, m, s = match.groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


_TC_INCREMENT_RE = re.compile(r"^(?:\d+/)?(\d+(?:\.\d+)?)\s*\+\s*(\d+(?:\.\d+)?)$")


def parse_increment(time_control: str) -> float:
    """Extract Fischer increment seconds from a PGN TimeControl string (e.g. '180+2' -> 2.0)."""
    if time_control is None:
        return 0.0
    raw = str(time_control).strip()
    if not raw or raw in ("-", "?", "*"):
        return 0.0
    first_period = raw.split(":", 1)[0].strip()
    match = _TC_INCREMENT_RE.match(first_period)
    if not match:
        return 0.0
    inc = float(match.group(2))
    return inc if math.isfinite(inc) else 0.0


def compute_move_time(
    prev_clk: float | None,
    curr_clk: float | None,
    increment: float,
    neg_tolerance: float = 1.0,
) -> float | None:
    """Compute elapsed seconds for a move, rejecting clock-addition/sign anomalies."""
    if prev_clk is None or curr_clk is None:
        return None
    raw_dt = prev_clk + increment - curr_clk
    if raw_dt < -neg_tolerance:
        return None
    return round(max(0.0, raw_dt), 2)


def score_to_cp(score: chess.engine.PovScore, turn: chess.Color) -> int:
    """convert stockfish pov score into bounded centipawns."""
    pov = score.pov(turn)
    if pov.is_mate():
        mate_in = pov.mate()
        return 10000 - abs(mate_in) * 100 if mate_in > 0 else -10000 + abs(mate_in) * 100
    return max(-10000, min(10000, pov.score()))


def get_elo_bracket(elo: int) -> str:
    """map lichess glicko-2 rating into calibrated brackets."""
    if elo < 1600:
        return "under_1600"
    elif elo < 1900:
        return "1600_1899"
    elif elo < 2200:
        return "1900_2199"
    return "2200_plus"


# ==============================================================================
# 8. STOCKFISH CALIBRATION
# ==============================================================================

def _compute_time_cv_stats(grp: pd.DataFrame, default_mean: float = 1.15, default_std: float = 0.25) -> tuple[float, float]:
    """compute mean and std of player-level move_time CV for players with enough moves."""
    cvs = []
    for _, p_grp in grp.groupby("player"):
        if len(p_grp) < MIN_CV_MOVES:
            continue
        mean_t = float(p_grp["move_time"].mean())
        if mean_t > 0:
            std_t = float(p_grp["move_time"].std(ddof=1))
            if pd.notna(std_t):
                cvs.append(std_t / mean_t)
    if len(cvs) >= 2:
        s = pd.Series(cvs)
        return round(float(s.mean()), 4), round(max(float(s.std(ddof=1)), 0.15), 4)
    if len(cvs) == 1:
        return round(float(cvs[0]), 4), default_std
    return default_mean, default_std


def _resolve_pending_move(
    pending_move: dict,
    pending_turn: chess.Color,
    board: chess.Board,
    engine,
    node_limit: int,
    info: dict | None = None,
) -> dict:
    """Resolve cp_loss for a pending non-top1 move on the immediate post-move board."""
    if board.is_checkmate():
        # Side that just moved delivered checkmate
        played_cp = 10000 if board.turn != pending_turn else -10000
    elif board.is_stalemate() or board.is_insufficient_material():
        played_cp = 0
    else:
        if info is None:
            info = engine.analyse(board, chess.engine.Limit(nodes=node_limit))
        played_cp = score_to_cp(info["score"], pending_turn)

    pending_move["cp_loss"] = max(0, min(1000, pending_move["best_cp"] - played_cp))
    return pending_move


def evaluate_game_moves(game: chess.pgn.Game, speed: str, engine, node_limit: int = NODE_LIMIT) -> list[dict]:
    """Evaluate all eligible moves in a single PGN game with exact pending-move and clock handling."""
    if (
        game.headers.get("WhiteTitle") in EXCLUDED_TITLES
        or game.headers.get("BlackTitle") in EXCLUDED_TITLES
    ):
        return []

    try:
        w_elo = int(game.headers.get("WhiteElo", 1500))
        b_elo = int(game.headers.get("BlackElo", 1500))
    except ValueError:
        return []

    if min(w_elo, b_elo) < MIN_BASELINE_ELO:
        return []

    increment = parse_increment(game.headers.get("TimeControl", ""))
    players = {
        chess.WHITE: game.headers.get("White", "").strip().lower(),
        chess.BLACK: game.headers.get("Black", "").strip().lower(),
    }
    brackets = {chess.WHITE: get_elo_bracket(w_elo), chess.BLACK: get_elo_bracket(b_elo)}
    prev_clocks = {chess.WHITE: None, chess.BLACK: None}
    board = game.board()
    ply = 0
    pending_move = None
    pending_turn = None
    game_rows = []

    for node in game.mainline():
        ply += 1
        move = node.move
        turn = board.turn
        clk = parse_clock(" ".join(node.comments))
        move_time = compute_move_time(prev_clocks[turn], clk, increment)

        need_record = ply > 10 and move_time is not None
        need_resolve = pending_move is not None

        if need_resolve or need_record:
            info = engine.analyse(board, chess.engine.Limit(nodes=node_limit))

            if need_resolve:
                game_rows.append(
                    _resolve_pending_move(pending_move, pending_turn, board, engine, node_limit, info=info)
                )
                pending_move = None
                pending_turn = None

            if need_record:
                best_move = info["pv"][0] if info.get("pv") else None
                curr_best_cp = score_to_cp(info["score"], turn)
                is_top1 = int(move == best_move)
                rec = {
                    "player": players[turn],
                    "speed": speed,
                    "elo_bracket": brackets[turn],
                    "move_time": move_time,
                    "best_cp": curr_best_cp,
                    "cp_loss": 0,
                    "top1_match": is_top1,
                }
                if is_top1:
                    game_rows.append(rec)
                else:
                    pending_move = rec
                    pending_turn = turn

        # Always update clock anchor (resets to None on missing clock to prevent multi-move drift)
        prev_clocks[turn] = clk
        board.push(move)

    if pending_move is not None:
        game_rows.append(
            _resolve_pending_move(pending_move, pending_turn, board, engine, node_limit, info=None)
        )

    return game_rows


def calibrate_from_pgns(total_games: int):
    """evaluate both players across blitz and rapid pgn files in single-pass mode."""
    print(f"\n[*] Starting Stockfish calibration on {total_games:,} games ({NODE_LIMIT:,} nodes per position).")

    engine_path = resolve_stockfish_path()
    engine = chess.engine.SimpleEngine.popen_uci(engine_path)
    engine.configure({"Threads": 4, "Hash": 256})
    rows = []

    try:
        pbar = tqdm(total=total_games, desc="Evaluating games", unit="game")
        for speed, pgn_path in PGN_FILES.items():
            with open(pgn_path, "r", encoding="utf-8", errors="replace") as f:
                while True:
                    game = chess.pgn.read_game(f)
                    if game is None:
                        break
                    pbar.update(1)
                    rows.extend(evaluate_game_moves(game, speed, engine, NODE_LIMIT))

        pbar.close()
    finally:
        engine.quit()

    if not rows:
        raise RuntimeError("No valid moves were collected during calibration.")

    df = pd.DataFrame(rows)
    df["capped_cp_loss"] = df["cp_loss"].clip(upper=CP_LOSS_CAP)
    stats = {"control_0": {}}

    # global statistics per speed (computed first as fallback for sparse brackets)
    global_cv = {}
    for speed, grp in df.groupby("speed"):
        cv_mean, cv_std = _compute_time_cv_stats(grp)
        global_cv[speed] = (cv_mean, cv_std)
        stats["control_0"].setdefault(speed, {})["global"] = {
            "sample_moves": int(len(grp)),
            "cp_loss_mean": round(float(grp["cp_loss"].mean()), 3),
            "cp_loss_std": round(float(grp["cp_loss"].std()), 3),
            "capped_cp_loss_mean": round(float(grp["capped_cp_loss"].mean()), 3),
            "capped_cp_loss_std": round(float(grp["capped_cp_loss"].std()), 3),
            "top1_mean": round(float(grp["top1_match"].mean()), 4),
            "top1_std": round(float(grp["top1_match"].std()), 4),
            "move_time_mean": round(float(grp["move_time"].mean()), 3),
            "move_time_std": round(float(grp["move_time"].std()), 3),
            "time_cv_mean": cv_mean,
            "time_cv_std": cv_std
        }

    # elo bracket statistics
    for (speed, bracket), grp in df.groupby(["speed", "elo_bracket"]):
        g_mean, g_std = global_cv.get(speed, (1.15, 0.25))
        cv_mean, cv_std = _compute_time_cv_stats(grp, default_mean=g_mean, default_std=g_std)
        stats["control_0"].setdefault(speed, {})[bracket] = {
            "sample_moves": int(len(grp)),
            "cp_loss_mean": round(float(grp["cp_loss"].mean()), 3),
            "cp_loss_std": round(float(grp["cp_loss"].std()), 3),
            "capped_cp_loss_mean": round(float(grp["capped_cp_loss"].mean()), 3),
            "capped_cp_loss_std": round(float(grp["capped_cp_loss"].std()), 3),
            "top1_mean": round(float(grp["top1_match"].mean()), 4),
            "top1_std": round(float(grp["top1_match"].std()), 4),
            "move_time_mean": round(float(grp["move_time"].mean()), 3),
            "move_time_std": round(float(grp["move_time"].std()), 3),
            "time_cv_mean": cv_mean,
            "time_cv_std": cv_std
        }

    output = {
        "node_limit": NODE_LIMIT,
        "min_elo": MIN_BASELINE_ELO,
        "total_games": total_games,
        "benchmarks": stats
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\n[OK] Saved benchmark: {len(df):,} moves -> {OUT_JSON}\n")
    print(df.groupby(["speed", "elo_bracket"])[["cp_loss", "top1_match", "move_time"]].mean().round(3))


# ==============================================================================
# 9. MAIN
# ==============================================================================

def main():
    if os.path.exists(OUT_JSON) and "--force" not in sys.argv:
        print(f"[*] Existing baseline found at {OUT_JSON}. Skipping (use --force to rebuild).")
        return

    total_games = download_all_speeds()
    blitz_count, _ = count_pgn_games(PGN_FILES["blitz"])
    rapid_count, _ = count_pgn_games(PGN_FILES["rapid"])

    if blitz_count < TARGET_PER_SPEED or rapid_count < TARGET_PER_SPEED:
        print("\n[ERROR] Dataset incomplete. Stockfish calibration cancelled.")
        print(f"Blitz: {blitz_count:,}/{TARGET_PER_SPEED:,}")
        print(f"Rapid: {rapid_count:,}/{TARGET_PER_SPEED:,}")
        print("[*] Run again to resume downloading.")
        return

    if total_games < TARGET_PER_SPEED * 2:
        raise RuntimeError("Unexpected total game count.")

    calibrate_from_pgns(total_games)


if __name__ == "__main__":
    main()