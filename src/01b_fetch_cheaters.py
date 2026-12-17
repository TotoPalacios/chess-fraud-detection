import argparse
import os
import re
import sys
import time
import glob
import json
from collections import deque
from pathlib import Path
from tqdm import tqdm

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from chess_fairplay.config import DATA_RAW_DIR, load_lichess_token
from chess_fairplay.engine import get_elo_bracket
from chess_fairplay.lichess_client import API_BASE, LichessClient, tqdm_spinner

RAW_DIR = str(DATA_RAW_DIR)
os.makedirs(RAW_DIR, exist_ok=True)

LICHESS_TOKEN = load_lichess_token()
CLIENT = LichessClient(token=LICHESS_TOKEN, min_interval=0.4)

TARGET_CHEATERS = 50
CHEATER_SPEED_TARGETS = {"blitz": 25, "rapid": 25}
CHEATER_BRACKET_CAP = 12  # max cheaters per (speed, elo_bracket) cell
MIN_HIGH_ELO_PER_SPEED = 0
HIGH_ELO_BRACKETS = frozenset({"2100_2399", "2400_plus"})
GAMES_PER_USER = 30
MAX_SEED_USERS = 80   # max accounts to crawl opponents from


# ------------------------------------------------------------------------------
# 1. SEED COLLECTION (LOCAL PGNS & HEADERS)
# ------------------------------------------------------------------------------
def get_seed_users() -> list[str]:
    """Collect starting usernames from existing files and PGNs in data/raw/."""
    pgn_files = glob.glob(os.path.join(RAW_DIR, "*.pgn"))
    seeds = []
    seen = set()

    sorted_files = sorted(
        pgn_files,
        key=lambda f: (0 if "cheater_1_" in f else 1 if "suspect_0_" in f else 2),
    )

    for filepath in sorted_files:
        base = os.path.basename(filepath)
        for prefix in ("cheater_1_", "suspect_0_", "control_0_"):
            if base.startswith(prefix):
                uname = base[len(prefix):-4]
                if uname and uname.lower() not in seen:
                    seen.add(uname.lower())
                    seeds.append(uname)

    pattern = re.compile(r'^\[(White|Black)\s+"([^"]+)"\]', re.MULTILINE)
    for filepath in sorted_files:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            for _, name in pattern.findall(f.read()):
                if name and name != "?" and name.lower() not in seen:
                    seen.add(name.lower())
                    seeds.append(name)

    return seeds


# ------------------------------------------------------------------------------
# 2. API QUERIES (OPPONENTS & PROFILE BATCHES)
# ------------------------------------------------------------------------------
def fetch_recent_opponents(username: str, max_games: int = 100) -> list[str]:
    """Fetch opponent usernames from a player's last N games (lightweight NDJSON)."""
    resp = CLIENT.get(
        f"{API_BASE}/games/user/{username.lower()}",
        params={
            "max": max_games,
            "perfType": "blitz,rapid",
            "moves": "false",
            "tags": "false",
            "clocks": "false",
            "evals": "false",
            "opening": "false",
        },
        headers={"Accept": "application/x-ndjson"},
        timeout=(10, 25),
    )
    if resp is None or resp.status_code != 200:
        return []

    opponents = set()
    for line in resp.text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            game = json.loads(line)
        except json.JSONDecodeError:
            continue
        for color in ("white", "black"):
            opp_name = game.get("players", {}).get(color, {}).get("user", {}).get("name")
            if opp_name and opp_name.lower() != username.lower():
                opponents.add(opp_name)

    return list(opponents)


def filter_tos_profiles(profiles: list[dict]) -> list[dict]:
    """Keep all profiles with tosViolation=True (including disabled accounts)."""
    return [
        p for p in profiles
        if p.get("tosViolation") is True and p.get("username")
    ]


def check_profiles_batch(usernames: list[str]) -> list[str]:
    """Return usernames from the batch that have tosViolation: true (including disabled accounts)."""
    profiles = CLIENT.fetch_users_batch(usernames, show_progress=False)
    return [p["username"] for p in filter_tos_profiles(profiles)]


def _assign_cheater_speed(
    profile: dict,
    speed_counts: dict[str, int],
    cell_counts: dict[tuple[str, str], int],
    high_elo_counts: dict[str, int] | None = None,
) -> tuple[str, str] | None:
    """Assign a tosViolation profile to an under-filled (speed, elo_bracket) cell."""
    perfs = profile.get("perfs", {})
    high_counts = high_elo_counts if high_elo_counts is not None else {"blitz": 0, "rapid": 0}
    options = []
    for sp in ("blitz", "rapid"):
        sp_target = CHEATER_SPEED_TARGETS[sp]
        if speed_counts[sp] >= sp_target:
            continue
        sp_perf = perfs.get(sp, {})
        sp_games = sp_perf.get("games", 0) or 0
        sp_elo = sp_perf.get("rating", 0) or 0
        if sp_games >= 10 and sp_elo > 0:
            bracket = get_elo_bracket(sp_elo)
            is_high = bracket in HIGH_ELO_BRACKETS
            rem_slots = sp_target - speed_counts[sp]
            rem_high_needed = max(0, MIN_HIGH_ELO_PER_SPEED - high_counts[sp])
            if not is_high and rem_slots <= rem_high_needed:
                continue
            if cell_counts.get((sp, bracket), 0) < CHEATER_BRACKET_CAP:
                priority = (0 if (is_high and rem_high_needed > 0) else 1, speed_counts[sp], cell_counts.get((sp, bracket), 0))
                options.append((priority, sp, bracket))
    if not options:
        return None
    options.sort()
    _, chosen_sp, chosen_bracket = options[0]
    return chosen_sp, chosen_bracket


# ------------------------------------------------------------------------------
# 3. SNOWBALL CRAWLER
# ------------------------------------------------------------------------------
def snowball_cheaters(seed_users: list[str]) -> tuple[list[str], dict[str, str]]:
    """Crawl opponents in waves and batch-check profiles until matched speed/Elo quotas are filled."""
    queue = deque(seed_users)
    crawled = set()
    checked_profiles = set()
    pending_batch = []
    cheaters = []
    cheaters_lower = set()
    cheater_speed_map: dict[str, str] = {}
    speed_counts = {"blitz": 0, "rapid": 0}
    high_elo_counts = {"blitz": 0, "rapid": 0}
    cell_counts: dict[tuple[str, str], int] = {}

    for existing in glob.glob(os.path.join(RAW_DIR, "cheater_1_*.pgn")):
        uname = os.path.basename(existing)[len("cheater_1_"):-4]
        if uname and uname.lower() not in cheaters_lower:
            cheaters_lower.add(uname.lower())
            cheaters.append(uname)

    if len(cheaters) >= TARGET_CHEATERS:
        print(f"[*] Already have {len(cheaters)}/{TARGET_CHEATERS} cheater_1 on disk. Skipping snowball search.")
        return cheaters, cheater_speed_map

    print(f"[*] Starting snowball search from {len(seed_users)} seed players (already have {len(cheaters)} cheater_1)...")

    def _consume_batch(batch: list[str]):
        profiles = filter_tos_profiles(CLIENT.fetch_users_batch(batch, show_progress=False))
        for p in profiles:
            if len(cheaters) >= TARGET_CHEATERS:
                break
            uname = p["username"]
            if uname.lower() in cheaters_lower:
                continue
            assigned = _assign_cheater_speed(p, speed_counts, cell_counts, high_elo_counts)
            if assigned is None:
                continue
            sp, bracket = assigned
            cheaters_lower.add(uname.lower())
            cheaters.append(uname)
            cheater_speed_map[uname] = sp
            speed_counts[sp] += 1
            if bracket in HIGH_ELO_BRACKETS:
                high_elo_counts[sp] += 1
            cell_counts[(sp, bracket)] = cell_counts.get((sp, bracket), 0) + 1
            queue.appendleft(uname)
            tqdm.write(f"    [CHEATER_1] {uname} ({sp}/{bracket}, {len(cheaters)}/{TARGET_CHEATERS})")

    for _ in tqdm_spinner(range(MAX_SEED_USERS), desc="Snowball crawling"):
        if len(cheaters) >= TARGET_CHEATERS or not queue:
            break

        current_user = queue.popleft()
        if current_user.lower() in crawled:
            continue
        crawled.add(current_user.lower())

        for opp in fetch_recent_opponents(current_user, max_games=100):
            if opp.lower() not in checked_profiles:
                checked_profiles.add(opp.lower())
                pending_batch.append(opp)

        while len(pending_batch) >= 300 and len(cheaters) < TARGET_CHEATERS:
            batch = pending_batch[:300]
            pending_batch = pending_batch[300:]
            _consume_batch(batch)

    if pending_batch and len(cheaters) < TARGET_CHEATERS:
        for i in range(0, len(pending_batch), 300):
            if len(cheaters) >= TARGET_CHEATERS:
                break
            _consume_batch(pending_batch[i:i + 300])

    return cheaters, cheater_speed_map


# ------------------------------------------------------------------------------
# 4. PGN DOWNLOADER & MAIN
# ------------------------------------------------------------------------------
def download_user_pgns(username: str, perf_type: str = "blitz,rapid") -> bool:
    """Download recent Blitz/Rapid games with clock timestamps (%clk)."""
    filepath = os.path.join(RAW_DIR, f"cheater_1_{username}.pgn")
    if os.path.exists(filepath):
        return True

    try:
        pgn_text = CLIENT.fetch_user_pgn(username, max_games=GAMES_PER_USER, perf_type=perf_type, opening=True)
        if pgn_text.strip():
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(pgn_text)
            return True
    except Exception as exc:
        tqdm.write(f"    [!] Download error for {username}: {exc}")
    return False


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Snowball-crawl matched Lichess tosViolation cheater_1 cohort.")
    parser.add_argument("--target-cheaters", type=int, default=50, help="Target total cheater_1 accounts (split 50/50 Blitz/Rapid).")
    parser.add_argument("--min-high-elo-per-speed", type=int, default=0, help="Reserved minimum 2100_2399/2400_plus cheaters per speed.")
    parser.add_argument("--bracket-cap", type=int, default=None, help="Max cheaters per (speed, elo_bracket) cell.")
    parser.add_argument("--max-seeds", type=int, default=80, help="Max seed players to crawl opponents from.")
    parser.add_argument("--games-per-user", type=int, default=30, help="Max recent games to download per player.")
    return parser


def main(argv: list[str] | None = None):
    global TARGET_CHEATERS, CHEATER_BRACKET_CAP, MIN_HIGH_ELO_PER_SPEED, GAMES_PER_USER, MAX_SEED_USERS
    args = build_arg_parser().parse_args(argv)

    TARGET_CHEATERS = max(2, int(args.target_cheaters))
    half = TARGET_CHEATERS // 2
    CHEATER_SPEED_TARGETS["blitz"] = half
    CHEATER_SPEED_TARGETS["rapid"] = TARGET_CHEATERS - half
    MIN_HIGH_ELO_PER_SPEED = max(0, int(args.min_high_elo_per_speed))
    CHEATER_BRACKET_CAP = (
        max(1, int(args.bracket_cap))
        if args.bracket_cap is not None
        else max(12, (half // 3) + 2)
    )
    GAMES_PER_USER = max(1, int(args.games_per_user))
    MAX_SEED_USERS = max(10, int(args.max_seeds))

    print("[+] LICHESS_TOKEN loaded from .env/env." if LICHESS_TOKEN else "[!] Warning: LICHESS_TOKEN not set.")

    seeds = get_seed_users()
    if not seeds:
        print("[!] No seed players found in data/raw/. Run 01a_fetch_suspects.py first.")
        return

    cheaters, cheater_speed_map = snowball_cheaters(seeds)
    print(f"\n[*] Total confirmed banned accounts collected: {len(cheaters)}")

    if cheaters:
        print("[*] Downloading PGNs for cheater_1 group...")
        for u in tqdm_spinner(cheaters, desc="Downloading cheater_1"):
            download_user_pgns(u, perf_type=cheater_speed_map.get(u, "blitz,rapid"))
            time.sleep(0.8)

    print("\n[OK] Done. Ready to run src/02_extract_features.py")


if __name__ == "__main__":
    main()
