import os
import re
import sys
import glob
import math
import time
import shutil
import threading
import chess
import chess.pgn
import chess.engine
import pandas as pd
from tqdm import tqdm
from itertools import cycle

RAW_DIR = "data/raw"
OUT_PATH = "data/processed/moves_dataset.parquet"

os.makedirs("data/processed", exist_ok=True)

CLK_REGEX = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")
GROUP_PREFIXES = ("cheater_1_", "suspect_0_", "control_0_", "legit_")
VALID_GROUPS = {"cheater_1", "suspect_0", "control_0", "legit"}

MAX_GAMES_PER_FILE = 15     # 15 recent games per player (~400-500 moves) is plenty
NODE_LIMIT = 12000          # fast chess.com-style review (~1.5ms per position)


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


# ------------------------------------------------------------------------------
# 1. CLI LOADING ANIMATION
# ------------------------------------------------------------------------------
def tqdm_spinner(iterable, desc=""):
    """minimalist cli progress loader with braille spinner and spaced king bar."""
    items = list(iterable)
    total = len(items) or 1
    frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    spinner = cycle(frames)
    stop_event = threading.Event()
    label = f"{desc:<22}"
    width = 14

    pbar = tqdm(total=total, bar_format="{desc}", leave=True)

    def render(frame):
        pct = min(pbar.n / total, 1.0)
        filled = int(width * pct)
        bar_str = ("♔ " * filled) + ("· " * (width - filled))
        pbar.set_description_str(f"{frame} {label} {bar_str} {pct*100:3.0f}%", refresh=False)
        pbar.refresh()

    def spin():
        while not stop_event.is_set():
            render(next(spinner))
            time.sleep(0.08)

    t = threading.Thread(target=spin, daemon=True)
    t.start()
    try:
        for item in items:
            yield item
            pbar.n += 1
    finally:
        stop_event.set()
        t.join()
        pbar.n = total
        render("✔")
        pbar.close()


# ------------------------------------------------------------------------------
# 2. PGN & ENGINE HELPER FUNCTIONS
# ------------------------------------------------------------------------------
def parse_filename_metadata(filepath: str) -> tuple[str, int, str]:
    """extract group ('cheater_1', 'suspect_0', 'control_0'), binary label, and username."""
    filename = os.path.basename(filepath)
    parent_dir = os.path.basename(os.path.dirname(filepath)).lower()

    group = "unknown"
    username = filename[:-4].lower()

    # check filename prefix first (e.g. suspect_0_username.pgn)
    for prefix in GROUP_PREFIXES:
        if filename.lower().startswith(prefix):
            raw_group = prefix[:-1]
            group = "control_0" if raw_group == "legit" else raw_group
            username = filename[len(prefix):-4].lower()
            break

    # fallback to parent directory name (e.g. data/raw/suspect_0/username.pgn)
    if group == "unknown" and parent_dir in VALID_GROUPS:
        group = "control_0" if parent_dir == "legit" else parent_dir

    is_cheater = 1 if group == "cheater_1" else 0
    return group, is_cheater, username


def parse_clock(comment: str) -> float | None:
    """convert '[%clk 0:09:54.2]' pgn comment into total remaining seconds."""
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


def parse_speed(time_control: str) -> str:
    """classify game speed as 'blitz' or 'rapid' from base time control seconds."""
    if not time_control:
        return "rapid"
    base_str = str(time_control).split("+")[0].strip()
    try:
        base_secs = float(base_str)
    except ValueError:
        return "rapid"
    return "blitz" if base_secs < 480 else "rapid"


def parse_elo(val) -> int | None:
    """safely parse player rating headers, returning none if missing or invalid."""
    try:
        elo = int(val)
        return elo if elo > 0 else None
    except (ValueError, TypeError):
        return None


def score_to_cp(score: chess.engine.PovScore, turn: chess.Color) -> int:
    """convert stockfish evaluation (including mate scores) to centipawns from mover's pov."""
    pov = score.pov(turn)
    if pov.is_mate():
        mate_in = pov.mate()
        return 10000 - (abs(mate_in) * 100) if mate_in > 0 else -10000 + (abs(mate_in) * 100)
    return max(-10000, min(10000, pov.score()))


# ------------------------------------------------------------------------------
# 3. PGN FEATURE EXTRACTION (SINGLE-PASS OPTIMIZED)
# ------------------------------------------------------------------------------
def analyze_pgn_file(filepath: str, engine: chess.engine.SimpleEngine) -> list[dict]:
    """single-pass stockfish review reusing post-move evaluations to cut cpu work in half."""
    group, is_cheater, target_user = parse_filename_metadata(filepath)
    rows = []
    games_processed = 0

    with open(filepath, encoding="utf-8", errors="ignore") as f:
        while games_processed < MAX_GAMES_PER_FILE:
            game = chess.pgn.read_game(f)
            if game is None:
                break

            white = game.headers.get("White", "").lower()
            black = game.headers.get("Black", "").lower()
            if target_user == white:
                target_color = chess.WHITE
                player_elo = parse_elo(game.headers.get("WhiteElo"))
                opp_elo = parse_elo(game.headers.get("BlackElo"))
            elif target_user == black:
                target_color = chess.BLACK
                player_elo = parse_elo(game.headers.get("BlackElo"))
                opp_elo = parse_elo(game.headers.get("WhiteElo"))
            else:
                continue

            games_processed += 1
            game_id = game.headers.get("Site", "").split("/")[-1]
            time_control = game.headers.get("TimeControl", "")
            increment = parse_increment(time_control)
            date_played = game.headers.get("UTCDate", "")

            board = game.board()
            prev_clock = None
            ply = 0
            pending_move = None

            for node in game.mainline():
                ply += 1
                move = node.move
                turn = board.turn
                clk = parse_clock(" ".join(node.comments))

                if pending_move is not None:
                    info_after = engine.analyse(board, chess.engine.Limit(nodes=NODE_LIMIT))
                    played_cp = score_to_cp(info_after["score"], target_color)
                    cp_loss = max(0, min(1000, pending_move["best_cp"] - played_cp))
                    pending_move["cp_loss"] = cp_loss
                    rows.append(pending_move)
                    pending_move = None

                if turn == target_color:
                    move_time = None
                    if prev_clock is not None and clk is not None:
                        move_time = round(max(0.0, prev_clock + increment - clk), 2)

                    if ply > 10 and clk is not None and move_time is not None:
                        info = engine.analyse(board, chess.engine.Limit(nodes=NODE_LIMIT))
                        best_move = info["pv"][0] if "pv" in info else None
                        best_cp = score_to_cp(info["score"], turn)
                        is_top1 = int(move == best_move)

                        record = {
                            "game_id": game_id,
                            "date": date_played,
                            "time_control": time_control,
                            "speed": parse_speed(time_control),
                            "player": target_user,
                            "group": group,
                            "is_cheater_label": is_cheater,
                            "player_elo": player_elo,
                            "opp_elo": opp_elo,
                            "move_number": (ply + 1) // 2,
                            "clock_seconds": clk,
                            "move_time": move_time,
                            "best_cp": best_cp,
                            "cp_loss": 0,
                            "top1_match": is_top1
                        }

                        if is_top1:
                            rows.append(record)
                        else:
                            pending_move = record

                    if clk is not None:
                        prev_clock = clk

                board.push(move)

            if pending_move is not None:
                info_after = engine.analyse(board, chess.engine.Limit(nodes=NODE_LIMIT))
                played_cp = score_to_cp(info_after["score"], target_color)
                pending_move["cp_loss"] = max(0, min(1000, pending_move["best_cp"] - played_cp))
                rows.append(pending_move)

    return rows


# ------------------------------------------------------------------------------
# 4. MAIN PIPELINE
# ------------------------------------------------------------------------------
def main():
    # search recursively so both flat files and cohort subfolders are picked up
    pgn_files = sorted(glob.glob(os.path.join(RAW_DIR, "**", "*.pgn"), recursive=True))
    if not pgn_files:
        print("[!] No .pgn files found in data/raw/. Run the download scripts first.")
        return

    group_counts = {}
    for fp in pgn_files:
        grp, _, _ = parse_filename_metadata(fp)
        group_counts[grp] = group_counts.get(grp, 0) + 1
    print(f"[*] Discovered {len(pgn_files)} PGN files: {group_counts}")

    engine_path = resolve_stockfish_path()
    print(f"[*] Starting Stockfish engine ({engine_path}, {NODE_LIMIT:,}-node mode)...")
    engine = chess.engine.SimpleEngine.popen_uci(engine_path)
    engine.configure({"Threads": 4, "Hash": 256})

    all_rows = []
    try:
        for filepath in tqdm_spinner(pgn_files, desc="Analyzing PGNs"):
            file_rows = analyze_pgn_file(filepath, engine)
            all_rows.extend(file_rows)
    finally:
        engine.quit()

    df = pd.DataFrame(all_rows)
    df.to_parquet(OUT_PATH, index=False)

    print(f"\n[OK] Saved {len(df):,} evaluated moves to {OUT_PATH}\n")
    summary = df.groupby("group")[["cp_loss", "top1_match", "move_time"]].mean()
    print(summary.round(3))


if __name__ == "__main__":
    main()