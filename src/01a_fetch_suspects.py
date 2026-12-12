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

GAMES_PER_USER = 30
SUSPECT_SCORE_THRESHOLD = 3   # exploratory selection score (not cheating proof)

TARGET_COUNTS = {
    "suspect_0": 80,
    "control_0": 100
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
# 3. API QUERIES & HEURISTIC SCORING
# ------------------------------------------------------------------------------
def get_recent_tournament_players(max_tournaments=60):
    """Fetch unique usernames from recent Blitz and Rapid Arena tournaments."""
    print("[*] Fetching recent Blitz and Rapid tournaments from Lichess...")
    resp = SESSION.get(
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
        try:
            r = SESSION.get(
                f"https://lichess.org/api/tournament/{t_id}/results",
                params={"nb": 300},
                headers={"Accept": "application/x-ndjson"},
                timeout=15
            )
            if r.status_code == 200:
                for line in r.text.strip().split("\n"):
                    if line:
                        usernames.add(json.loads(line)["username"])
            elif r.status_code == 429:
                time.sleep(5)
        except requests.RequestException:
            continue
        time.sleep(0.35)

    print(f"[+] Collected {len(usernames)} unique Blitz/Rapid players.\n")
    return list(usernames)


def fetch_users_batch(usernames):
    """Fetch user profiles in batches of up to 300 per request."""
    profiles = []
    batches = [usernames[i:i + 300] for i in range(0, len(usernames), 300)]
    for batch in tqdm_spinner(batches, desc="Fetching user profiles"):
        try:
            resp = SESSION.post(
                "https://lichess.org/api/users",
                data=",".join(batch),
                headers={"Accept": "application/json"},
                timeout=20
            )
            if resp.status_code == 200:
                profiles.extend(resp.json())
            elif resp.status_code == 429:
                time.sleep(6)
        except requests.RequestException:
            pass
        time.sleep(0.5)
    return profiles


def extract_profile_signals(profile, now_ms):
    """Extract rating, RD, games, and account age from a Lichess user profile."""
    perfs = profile.get("perfs", {})
    rapid = perfs.get("rapid", {})
    blitz = perfs.get("blitz", {})

    rapid_elo = rapid.get("rating", 0) or 0
    blitz_elo = blitz.get("rating", 0) or 0
    rapid_games = rapid.get("games", 0) or 0
    blitz_games = blitz.get("games", 0) or 0

    if blitz_elo > rapid_elo:
        best_elo, best_games = blitz_elo, blitz_games
        best_rd = blitz.get("rd", 0) or 0
        best_prov = bool(blitz.get("prov", False))
    else:
        best_elo, best_games = rapid_elo, rapid_games
        best_rd = rapid.get("rd", 0) or 0
        best_prov = bool(rapid.get("prov", False))

    total_games = rapid_games + blitz_games
    created_at = profile.get("createdAt")
    age_days = ((now_ms - created_at) / (1000 * 86400)) if created_at else None

    return {
        "best_elo": best_elo,
        "best_games": best_games,
        "best_rd": best_rd,
        "best_prov": best_prov,
        "total_games": total_games,
        "age_days": age_days,
    }


def score_profile_base(sig):
    """Compute base heuristic points from profile snapshot before rating history."""
    pts = 0
    reasons = []

    age = sig["age_days"]
    elo = sig["best_elo"]
    rd = sig["best_rd"]
    games = sig["best_games"]

    if age is not None and age <= 180:
        pts += 1
        reasons.append(f"age={int(age)}d")
    if elo >= 1800:
        pts += 1
        reasons.append(f"elo>={elo}")
    if elo >= 2100:
        pts += 1
        reasons.append("elo>=2100")
    if elo >= 2400:
        pts += 1
        reasons.append("elo>=2400")
    if sig["best_prov"] or rd >= 110:
        pts += 1
        reasons.append(f"rd={rd}")
    if 0 < games <= 50:
        pts += 1
        reasons.append(f"games={games}")

    return pts, reasons


def _max_directional_gain(series):
    """Compute maximum upward trough-to-subsequent-peak gain in a chronological rating series."""
    if len(series) < 2:
        return 0
    min_so_far = series[0]
    best_gain = 0
    for rating in series[1:]:
        if rating < min_so_far:
            min_so_far = rating
        else:
            gain = rating - min_so_far
            if gain > best_gain:
                best_gain = gain
    return int(round(best_gain))


def compute_elo_gains(history, now_ts=None):
    """Compute max directional 30d and 90d Elo gains across Blitz and Rapid rating history."""
    if not isinstance(history, list):
        return 0, 0

    if now_ts is None:
        now_ts = datetime.now(timezone.utc).timestamp()

    cutoff_30d = now_ts - (30 * 86400)
    cutoff_90d = now_ts - (90 * 86400)

    max_gain_30d = 0
    max_gain_90d = 0

    for perf in history:
        if not isinstance(perf, dict) or perf.get("name") not in ("Blitz", "Rapid"):
            continue
        points = perf.get("points")
        if not isinstance(points, list) or len(points) < 2:
            continue

        parsed = []
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) < 4:
                continue
            y, m, d, rating = point[:4]
            if isinstance(rating, bool) or not isinstance(rating, (int, float)) or rating <= 0:
                continue
            try:
                ts = datetime(int(y), int(m) + 1, int(d), tzinfo=timezone.utc).timestamp()
            except (ValueError, TypeError):
                continue
            parsed.append((ts, float(rating)))

        if len(parsed) < 2:
            continue

        parsed.sort(key=lambda item: item[0])

        for cutoff, is_30d in ((cutoff_30d, True), (cutoff_90d, False)):
            in_window = [r for ts, r in parsed if ts >= cutoff]
            if not in_window:
                continue
            pre_window = [r for ts, r in parsed if ts < cutoff]
            series = ([pre_window[-1]] if pre_window else []) + in_window
            gain = _max_directional_gain(series)
            if is_30d:
                max_gain_30d = max(max_gain_30d, gain)
            else:
                max_gain_90d = max(max_gain_90d, gain)

    return max_gain_30d, max_gain_90d


def fetch_elo_gains(username, max_retries=3):
    """Return max directional 30d and 90d Elo gains across Blitz and Rapid from rating-history."""
    resp = None
    for attempt in range(max_retries):
        try:
            resp = SESSION.get(
                f"https://lichess.org/api/user/{username}/rating-history",
                headers={"Accept": "application/json"},
                timeout=10
            )
            if resp.status_code == 200:
                break
            if resp.status_code == 429:
                wait_secs = 5 * (attempt + 1)
                tqdm.write(f"    [429 Rate Limit] Sleeping {wait_secs}s on {username}...")
                time.sleep(wait_secs)
                continue
            return 0, 0
        except requests.RequestException:
            if attempt < max_retries - 1:
                time.sleep(2)
                continue
            return 0, 0

    if resp is None or resp.status_code != 200:
        return 0, 0

    try:
        history = resp.json()
    except ValueError:
        return 0, 0

    return compute_elo_gains(history)


def print_funnel_diagnostics(active_profiles, now_ms):
    """Print population counts across exploratory thresholds to diagnose bottlenecks."""
    ages = []
    elos = []
    rds = []
    missing_age = 0
    missing_elo = 0

    for p in active_profiles:
        sig = extract_profile_signals(p, now_ms)
        if sig["age_days"] is None:
            missing_age += 1
        else:
            ages.append(sig["age_days"])
        if sig["best_elo"] <= 0:
            missing_elo += 1
        elos.append(sig["best_elo"])
        rds.append(sig["best_rd"])

    print("[*] Population Funnel Diagnostics:")
    print(f"    Total active accounts : {len(active_profiles)}")
    print(f"    Age <= 150d         : {sum(1 for a in ages if a <= 150)}")
    print(f"    Age <= 365d         : {sum(1 for a in ages if a <= 365)}")
    print(f"    Best Elo >= 1800    : {sum(1 for e in elos if e >= 1800)}")
    print(f"    Best Elo >= 1600    : {sum(1 for e in elos if e >= 1600)}")
    print(f"    High RD (>= 110)    : {sum(1 for r in rds if r >= 110)}")
    print(f"    Missing age / Elo   : {missing_age} / {missing_elo}\n")


def classify_players(profiles, existing_suspects, existing_controls):
    """Select suspect_0 via heuristic scoring + rating spikes, and control_0 from stable players."""
    buckets = {"suspect_0": [], "control_0": []}
    need_suspects = max(0, TARGET_COUNTS["suspect_0"] - len(existing_suspects))
    need_controls = max(0, TARGET_COUNTS["control_0"] - len(existing_controls))

    now_ms = datetime.now(timezone.utc).timestamp() * 1000
    active_profiles = [
        p for p in profiles
        if p.get("username") and not p.get("disabled") and not p.get("tosViolation")
    ]
    print_funnel_diagnostics(active_profiles, now_ms)

    candidates = []
    for p in active_profiles:
        uname = p["username"]
        if uname.lower() in existing_suspects or uname.lower() in existing_controls:
            continue

        sig = extract_profile_signals(p, now_ms)
        if sig["total_games"] < 15:
            continue

        pts, reasons = score_profile_base(sig)
        age_ok = sig["age_days"] is not None and sig["age_days"] <= 365
        elo_ok = sig["best_elo"] >= 1600

        if pts >= 1 or age_ok or elo_ok:
            candidates.append((pts, uname, sig, reasons))

    candidates.sort(key=lambda c: (c[2]["best_elo"], c[0]), reverse=True)
    history_pool = [c for c in candidates if c[0] >= 1 or c[2]["best_elo"] >= 1650][:350]
    scored_suspects = []

    if need_suspects > 0 and history_pool:
        print(f"[*] Pass 1: Scoring up to {len(history_pool)} candidates (30d/90d Elo gains + profile signals)...")
        for base_pts, uname, sig, reasons in tqdm_spinner(history_pool, desc="Scoring candidates"):
            time.sleep(0.45)
            gain_30d, gain_90d = fetch_elo_gains(uname)
            pts = base_pts
            item_reasons = list(reasons)

            if gain_30d >= 100:
                pts += 2
                item_reasons.append(f"+{gain_30d}@30d")
            elif gain_30d >= 75:
                pts += 1
                item_reasons.append(f"+{gain_30d}@30d")

            if gain_90d >= 150:
                pts += 2
                item_reasons.append(f"+{gain_90d}@90d")

            if pts >= SUSPECT_SCORE_THRESHOLD:
                scored_suspects.append((pts, uname, sig, item_reasons))

    scored_suspects.sort(key=lambda x: (x[0], x[2]["best_elo"]), reverse=True)
    for pts, uname, sig, item_reasons in scored_suspects[:need_suspects]:
        buckets["suspect_0"].append(uname)
        print(f"    [SUSPECT_0 score={pts}] {uname} (Elo: {sig['best_elo']}, {', '.join(item_reasons)})")

    selected_suspect_set = {u.lower() for u in buckets["suspect_0"]}
    for p in active_profiles:
        if len(buckets["control_0"]) >= need_controls:
            break
        uname = p["username"]
        if (
            uname.lower() in existing_suspects
            or uname.lower() in existing_controls
            or uname.lower() in selected_suspect_set
        ):
            continue

        sig = extract_profile_signals(p, now_ms)
        age = sig["age_days"]
        elo = sig["best_elo"]
        if (
            sig["total_games"] >= 25
            and age is not None and age > 180
            and 1400 <= elo <= 2600
            and sig["best_rd"] < 100
            and not sig["best_prov"]
        ):
            buckets["control_0"].append(uname)

    return buckets


# ------------------------------------------------------------------------------
# 4. PGN DOWNLOADER & MAIN
# ------------------------------------------------------------------------------
def download_user_pgns(username, label_prefix, max_retries=3):
    """Download recent Blitz/Rapid games with clock timestamps (%clk)."""
    filepath = os.path.join(RAW_DIR, f"{label_prefix}_{username}.pgn")
    if os.path.exists(filepath):
        return True

    url = f"https://lichess.org/api/games/user/{username.lower()}"
    pgn_headers = {"Accept": "application/x-chess-pgn"}

    for attempt in range(max_retries):
        params = {
            "max": GAMES_PER_USER,
            "perfType": "blitz,rapid",
            "clocks": "true",
            "evals": "false",
            "opening": "true"
        }
        try:
            resp = SESSION.get(url, params=params, headers=pgn_headers, timeout=30)
            if resp.status_code == 200 and resp.text.strip():
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(resp.text)
                return True

            if resp.status_code == 429:
                wait_secs = 15 * (attempt + 1)
                tqdm.write(f"    [429 Rate Limit] Sleeping {wait_secs}s on {username}...")
                time.sleep(wait_secs)
                continue

            if resp.status_code == 404 and attempt == 0:
                fallback_params = {
                    "max": GAMES_PER_USER,
                    "clocks": "true",
                    "evals": "false",
                    "opening": "true"
                }
                r2 = SESSION.get(url, params=fallback_params, headers=pgn_headers, timeout=30)
                if r2.status_code == 200 and r2.text.strip():
                    with open(filepath, "w", encoding="utf-8") as f:
                        f.write(r2.text)
                    return True

            tqdm.write(f"    [!] Empty/non-200 PGN for {username} (status={resp.status_code})")
            return False
        except requests.RequestException as exc:
            if attempt < max_retries - 1:
                time.sleep(3)
                continue
            tqdm.write(f"    [!] Download error for {username}: {exc}")
            return False

    return False


def main():
    print("[+] LICHESS_TOKEN loaded from .env/env." if LICHESS_TOKEN else "[!] Warning: LICHESS_TOKEN not set.")

    existing_suspects, existing_controls = get_existing_counts()
    if len(existing_suspects) >= TARGET_COUNTS["suspect_0"] and len(existing_controls) >= TARGET_COUNTS["control_0"]:
        print(f"[*] Already have {len(existing_suspects)} suspect_0 and {len(existing_controls)} control_0 on disk. Skipping.")
        return

    usernames = get_recent_tournament_players(max_tournaments=60)
    profiles = fetch_users_batch(usernames)
    buckets = classify_players(profiles, existing_suspects, existing_controls)

    print("\n[*] New Players Selected:")
    for k, v in buckets.items():
        print(f"    - {k}: +{len(v)} players")

    saved_counts = {k: 0 for k in buckets}
    for label, users in buckets.items():
        if users:
            for u in tqdm_spinner(users, desc=f"Downloading {label}"):
                if download_user_pgns(u, label):
                    saved_counts[label] += 1
                time.sleep(1.5)

    print(f"\n[OK] Saved PGNs -> suspect_0: +{saved_counts['suspect_0']}, control_0: +{saved_counts['control_0']}. Ready for 01b / 02.")


if __name__ == "__main__":
    main()