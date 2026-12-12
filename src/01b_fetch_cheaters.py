import os
import re
import time
import glob
import json
import threading
import requests
from tqdm import tqdm
from itertools import cycle
from collections import deque

RAW_DIR = "data/raw"
os.makedirs(RAW_DIR, exist_ok=True)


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

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "ChessFairPlayResearch/1.0 (https://github.com/TotoPalacios/chess-fraud-detection)",
    **({"Authorization": f"Bearer {LICHESS_TOKEN}"} if LICHESS_TOKEN else {}),
})

TARGET_CHEATERS = 50
GAMES_PER_USER = 30
MAX_SEED_USERS = 40   # max accounts to crawl opponents from


# ------------------------------------------------------------------------------
# 1. CLI LOADING ANIMATION
# ------------------------------------------------------------------------------
def tqdm_spinner(iterable, desc=""):
    """Minimalist CLI progress loader with Braille spinner and spaced '♔' bar."""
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
# 2. SEED COLLECTION (LOCAL PGNS & HEADERS)
# ------------------------------------------------------------------------------
def get_seed_users():
    """Collect starting usernames from existing files and PGNs in data/raw/."""
    pgn_files = glob.glob(os.path.join(RAW_DIR, "*.pgn"))
    seeds = []
    seen = set()

    sorted_files = sorted(
        pgn_files,
        key=lambda f: (0 if "cheater_1_" in f else 1 if "suspect_0_" in f else 2)
    )

    for filepath in sorted_files:
        base = os.path.basename(filepath)
        for prefix in ("cheater_1_", "suspect_0_", "control_0_"):
            if base.startswith(prefix):
                uname = base[len(prefix):-4]
                if uname and uname not in seen:
                    seen.add(uname)
                    seeds.append(uname)

    pattern = re.compile(r'^\[(White|Black)\s+"([^"]+)"\]', re.MULTILINE)
    for filepath in sorted_files:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            for _, name in pattern.findall(f.read()):
                if name and name != "?" and name not in seen:
                    seen.add(name)
                    seeds.append(name)

    return seeds


# ------------------------------------------------------------------------------
# 3. API QUERIES (OPPONENTS & PROFILE BATCHES)
# ------------------------------------------------------------------------------
def fetch_recent_opponents(username, max_games=100):
    """Fetch opponent usernames from a player's last N games (lightweight NDJSON)."""
    url = f"https://lichess.org/api/games/user/{username.lower()}"
    params = {
        "max": max_games,
        "perfType": "blitz,rapid",
        "moves": "false",
        "tags": "false",
        "clocks": "false",
        "evals": "false",
        "opening": "false"
    }
    opponents = set()
    try:
        resp = SESSION.get(
            url,
            params=params,
            headers={"Accept": "application/x-ndjson"},
            timeout=20
        )
        if resp.status_code == 200:
            for line in resp.text.strip().split("\n"):
                if not line:
                    continue
                game = json.loads(line)
                for color in ("white", "black"):
                    user_info = game.get("players", {}).get(color, {}).get("user", {})
                    opp_name = user_info.get("name")
                    if opp_name and opp_name.lower() != username.lower():
                        opponents.add(opp_name)
        elif resp.status_code == 429:
            time.sleep(10)
    except (requests.RequestException, json.JSONDecodeError):
        pass
    return list(opponents)


def check_profiles_batch(usernames):
    """Return usernames from the batch that have tosViolation: true."""
    banned = []
    try:
        resp = SESSION.post(
            "https://lichess.org/api/users",
            data=",".join(usernames),
            headers={"Accept": "application/json"},
            timeout=20
        )
        if resp.status_code == 200:
            for p in resp.json():
                if p.get("tosViolation") is True and not p.get("disabled"):
                    banned.append(p.get("username"))
        elif resp.status_code == 429:
            time.sleep(10)
    except requests.RequestException:
        pass
    return banned


# ------------------------------------------------------------------------------
# 4. SNOWBALL CRAWLER
# ------------------------------------------------------------------------------
def snowball_cheaters(seed_users):
    """Crawl opponents in waves and batch-check profiles until TARGET_CHEATERS is reached."""
    queue = deque(seed_users)
    crawled = set()
    checked_profiles = set()
    pending_batch = []
    cheaters = []

    for existing in glob.glob(os.path.join(RAW_DIR, "cheater_1_*.pgn")):
        uname = os.path.basename(existing)[len("cheater_1_"):-4]
        if uname and uname not in cheaters:
            cheaters.append(uname)

    if len(cheaters) >= TARGET_CHEATERS:
        print(f"[*] Already have {len(cheaters)}/{TARGET_CHEATERS} cheater_1 on disk. Skipping snowball search.")
        return cheaters

    print(f"[*] Starting snowball search from {len(seed_users)} seed players (already have {len(cheaters)} cheater_1)...")

    pbar_iter = tqdm_spinner(range(MAX_SEED_USERS), desc="Snowball crawling")
    for _ in pbar_iter:
        if len(cheaters) >= TARGET_CHEATERS or not queue:
            break

        current_user = queue.popleft()
        if current_user.lower() in crawled:
            continue
        crawled.add(current_user.lower())

        opponents = fetch_recent_opponents(current_user, max_games=100)
        time.sleep(0.5)

        for opp in opponents:
            if opp.lower() not in checked_profiles:
                checked_profiles.add(opp.lower())
                pending_batch.append(opp)

        while len(pending_batch) >= 300 and len(cheaters) < TARGET_CHEATERS:
            batch = pending_batch[:300]
            pending_batch = pending_batch[300:]
            found = check_profiles_batch(batch)
            time.sleep(0.5)

            for uname in found:
                if uname not in cheaters:
                    cheaters.append(uname)
                    queue.appendleft(uname)
                    tqdm.write(f"    [CHEATER_1] {uname} ({len(cheaters)}/{TARGET_CHEATERS})")
                    if len(cheaters) >= TARGET_CHEATERS:
                        break

    if pending_batch and len(cheaters) < TARGET_CHEATERS:
        for i in range(0, len(pending_batch), 300):
            if len(cheaters) >= TARGET_CHEATERS:
                break
            found = check_profiles_batch(pending_batch[i:i + 300])
            time.sleep(0.5)
            for uname in found:
                if uname not in cheaters:
                    cheaters.append(uname)
                    tqdm.write(f"    [CHEATER_1] {uname} ({len(cheaters)}/{TARGET_CHEATERS})")
                    if len(cheaters) >= TARGET_CHEATERS:
                        break

    return cheaters


# ------------------------------------------------------------------------------
# 5. PGN DOWNLOADER
# ------------------------------------------------------------------------------
def download_user_pgns(username, max_retries=3):
    """Download recent Blitz/Rapid games with clock timestamps (%clk)."""
    filepath = os.path.join(RAW_DIR, f"cheater_1_{username}.pgn")
    if os.path.exists(filepath):
        return True

    url = f"https://lichess.org/api/games/user/{username.lower()}"
    params = {
        "max": GAMES_PER_USER,
        "perfType": "blitz,rapid",
        "clocks": "true",
        "evals": "false",
        "opening": "true"
    }
    for attempt in range(max_retries):
        try:
            resp = SESSION.get(
                url,
                params=params,
                headers={"Accept": "application/x-chess-pgn"},
                timeout=30
            )
            if resp.status_code == 200 and resp.text.strip():
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(resp.text)
                return True
            if resp.status_code == 429:
                wait_secs = 15 * (attempt + 1)
                tqdm.write(f"    [429 Rate Limit] Sleeping {wait_secs}s on {username}...")
                time.sleep(wait_secs)
                continue
            return False
        except requests.RequestException:
            if attempt < max_retries - 1:
                time.sleep(3)
                continue
            return False
    return False


# ------------------------------------------------------------------------------
# 6. MAIN PIPELINE
# ------------------------------------------------------------------------------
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
            time.sleep(1.2)

    print("\n[OK] Done. Ready to run src/02_extract_features.py")


if __name__ == "__main__":
    main()