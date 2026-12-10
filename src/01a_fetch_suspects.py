import os
import glob
import time
import json
import threading
import requests
from datetime import datetime, timezone
from tqdm import tqdm
from itertools import cycle

RAW_DIR = "data/raw"
os.makedirs(RAW_DIR, exist_ok=True)

HEADERS = {
    "Accept": "application/x-ndjson",
    "User-Agent": "ChessFairPlayResearch/1.0 (https://github.com/TotoPalacios/chess-fraud-detection)"
}

MAX_ACCOUNT_AGE_DAYS = 45
MIN_NEW_ACCOUNT_ELO = 2000 # ~1850 Chess.com equivalent
ELO_SPIKE_THRESHOLD = 250
GAMES_PER_USER = 30

TARGET_COUNTS = {
    "suspect_0": 35,
    "control_0": 25
}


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
# 2. LOCAL DISK INVENTORY
# ------------------------------------------------------------------------------
def get_existing_counts():
    """Count existing PGN files on disk so we never re-fetch completed groups."""
    suspects = [
        os.path.basename(f)[len("suspect_0_"):-4].lower()
        for f in glob.glob(os.path.join(RAW_DIR, "suspect_0_*.pgn"))
    ]
    controls = [
        os.path.basename(f)[len("control_0_"):-4].lower()
        for f in glob.glob(os.path.join(RAW_DIR, "control_0_*.pgn"))
    ] + [
        os.path.basename(f)[len("legit_"):-4].lower()
        for f in glob.glob(os.path.join(RAW_DIR, "legit_*.pgn"))
    ]
    return set(suspects), set(controls)


# ------------------------------------------------------------------------------
# 3. API QUERIES & CLASSIFICATION
# ------------------------------------------------------------------------------
def get_recent_tournament_players(max_tournaments=15):
    """Fetch unique usernames from recent Blitz and Rapid Arena tournaments."""
    print("[*] Fetching recent Blitz and Rapid tournaments from Lichess...")
    resp = requests.get(
        "https://lichess.org/api/tournament",
        headers={"Accept": "application/json"},
        timeout=15
    )
    resp.raise_for_status()
    data = resp.json()

    all_tournaments = data.get("started", []) + data.get("finished", [])
    valid_tournaments = [
        t for t in all_tournaments
        if t.get("perf", {}).get("key") in ("blitz", "rapid")
    ]

    usernames = set()
    for t in tqdm_spinner(valid_tournaments[:max_tournaments], desc="Scanning tournaments"):
        t_id = t["id"]
        r = requests.get(
            f"https://lichess.org/api/tournament/{t_id}/results",
            params={"nb": 300},
            headers=HEADERS,
            timeout=15
        )
        if r.status_code != 200:
            continue
        for line in r.text.strip().split("\n"):
            if line:
                usernames.add(json.loads(line)["username"])
        time.sleep(0.3)

    print(f"[+] Collected {len(usernames)} unique Blitz/Rapid players.\n")
    return list(usernames)


def fetch_users_batch(usernames):
    """Fetch user profiles in batches of up to 300 per request."""
    profiles = []
    batches = [usernames[i:i + 300] for i in range(0, len(usernames), 300)]
    for batch in tqdm_spinner(batches, desc="Fetching user profiles"):
        resp = requests.post(
            "https://lichess.org/api/users",
            data=",".join(batch),
            headers={"Accept": "application/json"},
            timeout=20
        )
        if resp.status_code == 200:
            profiles.extend(resp.json())
        time.sleep(0.5)
    return profiles


def has_recent_elo_spike(username, spike_threshold=ELO_SPIKE_THRESHOLD):
    """Check if the player gained more than X Elo points in the last 30 days."""
    try:
        resp = requests.get(
            f"https://lichess.org/api/user/{username}/rating-history",
            headers={"Accept": "application/json"},
            timeout=10
        )
        if resp.status_code != 200:
            return False
    except requests.RequestException:
        return False

    history = resp.json()
    thirty_days_ago = datetime.now(timezone.utc).timestamp() - (30 * 86400)

    for perf in history:
        if perf.get("name") not in ("Blitz", "Rapid"):
            continue
        points = perf.get("points", [])
        if len(points) < 2:
            continue

        recent_ratings = [
            rating for y, m, d, rating in points
            if datetime(y, m + 1, d, tzinfo=timezone.utc).timestamp() >= thirty_days_ago
        ]
        if len(recent_ratings) >= 2 and (max(recent_ratings) - min(recent_ratings)) >= spike_threshold:
            return True

    return False


def classify_players(profiles, existing_suspects, existing_controls):
    """Classify new player profiles only up to remaining quota."""
    buckets = {"suspect_0": [], "control_0": []}
    need_suspects = max(0, TARGET_COUNTS["suspect_0"] - len(existing_suspects))
    need_controls = max(0, TARGET_COUNTS["control_0"] - len(existing_controls))

    now_ms = datetime.now(timezone.utc).timestamp() * 1000
    remaining_for_spike = []

    print("[*] Pass 1: Filtering new +2000 accounts and baseline players...")
    for p in profiles:
        uname = p.get("username")
        if not uname or p.get("disabled") or p.get("tosViolation"):
            continue
        if uname.lower() in existing_suspects or uname.lower() in existing_controls:
            continue

        perfs = p.get("perfs", {})
        rapid_elo = perfs.get("rapid", {}).get("rating", 0)
        blitz_elo = perfs.get("blitz", {}).get("rating", 0)
        best_elo = max(rapid_elo, blitz_elo)
        total_games = perfs.get("rapid", {}).get("games", 0) + perfs.get("blitz", {}).get("games", 0)

        if total_games < 25:
            continue

        age_days = (now_ms - p.get("createdAt", now_ms)) / (1000 * 86400)

        if age_days <= MAX_ACCOUNT_AGE_DAYS and best_elo >= MIN_NEW_ACCOUNT_ELO:
            if len(buckets["suspect_0"]) < need_suspects:
                buckets["suspect_0"].append(uname)
                print(f"    [SUSPECT_0 - New +2000] {uname} (Age: {int(age_days)}d, Elo: {best_elo})")
            continue

        if best_elo >= 1600 and age_days <= 365:
            remaining_for_spike.append((uname, best_elo))

        if len(buckets["control_0"]) < need_controls:
            if age_days > 180 and 1400 <= best_elo <= 2200:
                buckets["control_0"].append(uname)

    still_need_suspects = need_suspects - len(buckets["suspect_0"])
    if still_need_suspects > 0 and remaining_for_spike:
        print(f"\n[*] Pass 2: Scanning for {still_need_suspects} sharp Elo spikes (+{ELO_SPIKE_THRESHOLD} in 30d)...")
        for uname, best_elo in tqdm_spinner(remaining_for_spike[:150], desc="Checking Elo history"):
            if len(buckets["suspect_0"]) >= need_suspects:
                break
            time.sleep(0.35)
            if has_recent_elo_spike(uname):
                buckets["suspect_0"].append(uname)
                tqdm.write(f"    [SUSPECT_0 - Elo Spike] {uname} (Elo: {best_elo})")

    return buckets


# ------------------------------------------------------------------------------
# 4. PGN DOWNLOADER & MAIN
# ------------------------------------------------------------------------------
def download_user_pgns(username, label_prefix):
    """Download recent Blitz/Rapid games with clock timestamps (%clk)."""
    filepath = os.path.join(RAW_DIR, f"{label_prefix}_{username}.pgn")
    if os.path.exists(filepath):
        return

    url = f"https://lichess.org/api/games/user/{username}"
    params = {
        "max": GAMES_PER_USER,
        "perfType": "blitz,rapid",
        "clocks": "true",
        "evals": "false",
        "opening": "true"
    }
    try:
        resp = requests.get(url, params=params, headers={"Accept": "application/x-chess-pgn"}, timeout=30)
        if resp.status_code == 200 and resp.text.strip():
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(resp.text)
    except requests.RequestException:
        pass


def main():
    existing_suspects, existing_controls = get_existing_counts()
    if len(existing_suspects) >= TARGET_COUNTS["suspect_0"] and len(existing_controls) >= TARGET_COUNTS["control_0"]:
        print(f"[*] Already have {len(existing_suspects)} suspect_0 and {len(existing_controls)} control_0 on disk. Skipping.")
        return

    usernames = get_recent_tournament_players(max_tournaments=15)
    profiles = fetch_users_batch(usernames)
    buckets = classify_players(profiles, existing_suspects, existing_controls)

    print("\n[*] New Players Selected:")
    for k, v in buckets.items():
        print(f"    - {k}: +{len(v)} players")

    for label, users in buckets.items():
        if users:
            for u in tqdm_spinner(users, desc=f"Downloading {label}"):
                download_user_pgns(u, label)
                time.sleep(0.7)

    print("\n[OK] Done. Ready for 01b / 02.")


if __name__ == "__main__":
    main()