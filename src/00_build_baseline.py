import os
import re
import sys
import json
import time
import random
import requests
import chess
import chess.pgn
import chess.engine
import pandas as pd
from tqdm import tqdm


# ==============================================================================
# CONFIGURATION
# ==============================================================================

ENGINE_PATH = r"stockfish\stockfish.exe"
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

API_BASE = "https://lichess.org/api"
HEADERS = {
    "User-Agent": "ChessFairPlayResearch/1.0 (https://github.com/TotoPalacios/chess-fraud-detection)"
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
    for attempt in range(6):
        try:
            response = requests.get(
                url,
                params=params,
                headers=headers or HEADERS,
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
        headers={**HEADERS, "Accept": "application/json"}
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
        headers={**HEADERS, "Accept": "application/x-chess-pgn"},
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
                headers={**HEADERS, "Accept": "application/x-chess-pgn"},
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
    response = api_get(f"{API_BASE}/tournament", headers={**HEADERS, "Accept": "application/json"})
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

def calibrate_from_pgns(total_games: int):
    """evaluate both players across blitz and rapid pgn files in single-pass mode."""
    print(f"\n[*] Starting Stockfish calibration on {total_games:,} games ({NODE_LIMIT:,} nodes per position).")

    engine = chess.engine.SimpleEngine.popen_uci(ENGINE_PATH)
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

                    if (
                        game.headers.get("WhiteTitle") in EXCLUDED_TITLES
                        or game.headers.get("BlackTitle") in EXCLUDED_TITLES
                    ):
                        continue

                    try:
                        w_elo = int(game.headers.get("WhiteElo", 1500))
                        b_elo = int(game.headers.get("BlackElo", 1500))
                    except ValueError:
                        continue

                    if min(w_elo, b_elo) < MIN_BASELINE_ELO:
                        continue

                    brackets = {chess.WHITE: get_elo_bracket(w_elo), chess.BLACK: get_elo_bracket(b_elo)}
                    prev_clocks = {chess.WHITE: None, chess.BLACK: None}
                    board = game.board()
                    ply = 0
                    pending_move = None

                    for node in game.mainline():
                        ply += 1
                        move = node.move
                        turn = board.turn
                        clk = parse_clock(" ".join(node.comments))

                        move_time = None
                        if prev_clocks[turn] is not None and clk is not None:
                            move_time = round(max(0.0, prev_clocks[turn] - clk), 2)

                        if ply > 10 and clk is not None:
                            info = engine.analyse(board, chess.engine.Limit(nodes=NODE_LIMIT))
                            best_move = info["pv"][0] if info.get("pv") else None
                            curr_best_cp = score_to_cp(info["score"], turn)

                            if pending_move is not None:
                                played_cp = -curr_best_cp
                                pending_move["cp_loss"] = max(0, min(1000, pending_move["best_cp"] - played_cp))
                                rows.append(pending_move)
                                pending_move = None

                            if move_time is not None:
                                is_top1 = int(move == best_move)
                                rec = {
                                    "speed": speed,
                                    "elo_bracket": brackets[turn],
                                    "move_time": move_time,
                                    "best_cp": curr_best_cp,
                                    "cp_loss": 0,
                                    "top1_match": is_top1
                                }
                                if is_top1:
                                    rows.append(rec)
                                else:
                                    pending_move = rec

                        if clk is not None:
                            prev_clocks[turn] = clk

                        board.push(move)

        pbar.close()
    finally:
        engine.quit()

    if not rows:
        raise RuntimeError("No valid moves were collected during calibration.")

    df = pd.DataFrame(rows)
    stats = {"control_0": {}}

    # elo bracket statistics
    for (speed, bracket), grp in df.groupby(["speed", "elo_bracket"]):
        stats["control_0"].setdefault(speed, {})[bracket] = {
            "sample_moves": int(len(grp)),
            "cp_loss_mean": round(float(grp["cp_loss"].mean()), 3),
            "cp_loss_std": round(float(grp["cp_loss"].std()), 3),
            "top1_mean": round(float(grp["top1_match"].mean()), 4),
            "top1_std": round(float(grp["top1_match"].std()), 4),
            "move_time_mean": round(float(grp["move_time"].mean()), 3),
            "move_time_std": round(float(grp["move_time"].std()), 3)
        }

    # global statistics per speed
    for speed, grp in df.groupby("speed"):
        stats["control_0"].setdefault(speed, {})["global"] = {
            "sample_moves": int(len(grp)),
            "cp_loss_mean": round(float(grp["cp_loss"].mean()), 3),
            "cp_loss_std": round(float(grp["cp_loss"].std()), 3),
            "top1_mean": round(float(grp["top1_match"].mean()), 4),
            "top1_std": round(float(grp["top1_match"].std()), 4),
            "move_time_mean": round(float(grp["move_time"].mean()), 3),
            "move_time_std": round(float(grp["move_time"].std()), 3)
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