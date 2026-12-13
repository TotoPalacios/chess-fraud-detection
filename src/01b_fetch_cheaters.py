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
from chess_fairplay.lichess_client import API_BASE, LichessClient, tqdm_spinner

RAW_DIR = str(DATA_RAW_DIR)
os.makedirs(RAW_DIR, exist_ok=True)

LICHESS_TOKEN = load_lichess_token()
CLIENT = LichessClient(token=LICHESS_TOKEN, min_interval=0.4)

TARGET_CHEATERS = 50
GAMES_PER_USER = 30
MAX_SEED_USERS = 40   # max accounts to crawl opponents from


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


def check_profiles_batch(usernames: list[str]) -> list[str]:
    """Return usernames from the batch that have tosViolation: true and are not disabled."""
    profiles = CLIENT.fetch_users_batch(usernames, show_progress=False)
    return [
        p.get("username")
        for p in profiles
        if p.get("tosViolation") is True and not p.get("disabled") and p.get("username")
    ]


# ------------------------------------------------------------------------------
# 3. SNOWBALL CRAWLER
# ------------------------------------------------------------------------------
def snowball_cheaters(seed_users: list[str]) -> list[str]:
    """Crawl opponents in waves and batch-check profiles until TARGET_CHEATERS is reached."""
    queue = deque(seed_users)
    crawled = set()
    checked_profiles = set()
    pending_batch = []
    cheaters = []
    cheaters_lower = set()

    for existing in glob.glob(os.path.join(RAW_DIR, "cheater_1_*.pgn")):
        uname = os.path.basename(existing)[len("cheater_1_"):-4]
        if uname and uname.lower() not in cheaters_lower:
            cheaters_lower.add(uname.lower())
            cheaters.append(uname)

    if len(cheaters) >= TARGET_CHEATERS:
        print(f"[*] Already have {len(cheaters)}/{TARGET_CHEATERS} cheater_1 on disk. Skipping snowball search.")
        return cheaters

    print(f"[*] Starting snowball search from {len(seed_users)} seed players (already have {len(cheaters)} cheater_1)...")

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
            for uname in check_profiles_batch(batch):
                if uname.lower() not in cheaters_lower:
                    cheaters_lower.add(uname.lower())
                    cheaters.append(uname)
                    queue.appendleft(uname)
                    tqdm.write(f"    [CHEATER_1] {uname} ({len(cheaters)}/{TARGET_CHEATERS})")
                    if len(cheaters) >= TARGET_CHEATERS:
                        break

    if pending_batch and len(cheaters) < TARGET_CHEATERS:
        for i in range(0, len(pending_batch), 300):
            if len(cheaters) >= TARGET_CHEATERS:
                break
            for uname in check_profiles_batch(pending_batch[i:i + 300]):
                if uname.lower() not in cheaters_lower:
                    cheaters_lower.add(uname.lower())
                    cheaters.append(uname)
                    tqdm.write(f"    [CHEATER_1] {uname} ({len(cheaters)}/{TARGET_CHEATERS})")
                    if len(cheaters) >= TARGET_CHEATERS:
                        break

    return cheaters


# ------------------------------------------------------------------------------
# 4. PGN DOWNLOADER & MAIN
# ------------------------------------------------------------------------------
def download_user_pgns(username: str) -> bool:
    """Download recent Blitz/Rapid games with clock timestamps (%clk)."""
    filepath = os.path.join(RAW_DIR, f"cheater_1_{username}.pgn")
    if os.path.exists(filepath):
        return True

    try:
        pgn_text = CLIENT.fetch_user_pgn(username, max_games=GAMES_PER_USER, perf_type="blitz,rapid", opening=True)
        if pgn_text.strip():
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(pgn_text)
            return True
    except Exception:
        pass
    return False


def main():
    print("[+] LICHESS_TOKEN loaded from .env/env." if LICHESS_TOKEN else "[!] Warning: LICHESS_TOKEN not set.")

    seeds = get_seed_users()
    if not seeds:
        print("[!] No seed players found in data/raw/. Run 01a_fetch_suspects.py first.")
        return

    cheaters = snowball_cheaters(seeds)
    print(f"\n[*] Total confirmed banned accounts collected: {len(cheaters)}")

    if cheaters:
        print("[*] Downloading PGNs for cheater_1 group...")
        for u in tqdm_spinner(cheaters, desc="Downloading cheater_1"):
            download_user_pgns(u)
            time.sleep(0.8)

    print("\n[OK] Done. Ready to run src/02_extract_features.py")


if __name__ == "__main__":
    main()
