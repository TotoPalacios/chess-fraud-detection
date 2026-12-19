import argparse
import os
import sys
import glob
import time
from datetime import datetime, timezone
from pathlib import Path
from tqdm import tqdm

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from chess_fairplay.config import DATA_RAW_DIR, load_lichess_token
from chess_fairplay.engine import get_elo_bracket, summarize_existing_pgn_quotas
from chess_fairplay.lichess_client import API_BASE, LichessClient, tqdm_spinner

RAW_DIR = str(DATA_RAW_DIR)
os.makedirs(RAW_DIR, exist_ok=True)

LICHESS_TOKEN = load_lichess_token()
CLIENT = LichessClient(token=LICHESS_TOKEN, min_interval=0.35)

GAMES_PER_USER = 30
SUSPECT_SCORE_THRESHOLD = 3   # exploratory selection score (not cheating proof)

TARGET_COUNTS = {
    "suspect_0": 80,
    "control_0": 100,
}
CONTROL_SPEED_TARGETS = {"blitz": 50, "rapid": 50}
CONTROL_BRACKET_CAP = 18  # max controls per (speed, elo_bracket) cell to avoid single-bracket dominance
HIGH_ELO_BRACKETS = frozenset({"2100_2399", "2400_plus"})


# ------------------------------------------------------------------------------
# 1. LOCAL DISK INVENTORY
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
# 2. API QUERIES & HEURISTIC SCORING
# ------------------------------------------------------------------------------
def get_recent_tournament_players(max_tournaments: int = 60):
    """Fetch unique usernames from recent Blitz and Rapid Arena tournaments."""
    print("[*] Fetching recent Blitz and Rapid tournaments from Lichess...")
    data = CLIENT.fetch_tournaments()
    all_tournaments = data.get("started", []) + data.get("finished", [])
    valid_tournaments = [
        t for t in all_tournaments
        if t.get("perf", {}).get("key") in ("blitz", "rapid")
    ]

    usernames = set()
    for t in tqdm_spinner(valid_tournaments[:max_tournaments], desc="Scanning tournaments"):
        for row in CLIENT.fetch_tournament_results(t["id"], nb=300):
            uname = row.get("username")
            if uname:
                usernames.add(uname)

    print(f"[+] Collected {len(usernames)} unique Blitz/Rapid players.\n")
    return list(usernames)


def fetch_users_batch(usernames: list[str]) -> list[dict]:
    """Fetch user profiles in batches of up to 300 per request."""
    return CLIENT.fetch_users_batch(usernames, show_progress=True)


def extract_profile_signals(profile: dict, now_ms: float) -> dict:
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


def score_profile_base(sig: dict) -> tuple[int, list[str], bool]:
    """Compute base heuristic points without auto-flagging established high-Elo masters.

    Returns (points, reasons, has_behavioral_anomaly) where high Elo contributes at most +1
    and NEVER triggers suspect status on its own without young age, volatility, or rating spikes.
    """
    pts = 0
    reasons = []
    has_behavioral_anomaly = False

    age = sig["age_days"]
    elo = sig["best_elo"]
    rd = sig["best_rd"]
    games = sig["best_games"]

    if age is not None and age <= 180:
        pts += 1
        has_behavioral_anomaly = True
        reasons.append(f"age={int(age)}d")
    if sig["best_prov"] or rd >= 110:
        pts += 1
        has_behavioral_anomaly = True
        reasons.append(f"rd={rd}")
    if 0 < games <= 50:
        pts += 1
        has_behavioral_anomaly = True
        reasons.append(f"games={games}")

    # High Elo adds at most +1 contextual point (never 3 stacked Elo points that auto-flag clean 2400+ masters)
    if elo >= 2000:
        pts += 1
        reasons.append(f"elo={elo}")

    return pts, reasons, has_behavioral_anomaly


def _max_directional_gain(series: list[float]) -> int:
    """Compute maximum upward trough-to-subsequent-peak gain in a chronological rating series."""
    if len(series) < 2:
        return 0
    min_so_far = series[0]
    best_gain = 0.0
    for rating in series[1:]:
        if rating < min_so_far:
            min_so_far = rating
        else:
            gain = rating - min_so_far
            if gain > best_gain:
                best_gain = gain
    return int(round(best_gain))


def compute_elo_gains(history, now_ts=None) -> tuple[int, int]:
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


def fetch_elo_gains(username: str) -> tuple[int, int]:
    """Return max directional 30d and 90d Elo gains across Blitz and Rapid from rating-history."""
    return compute_elo_gains(CLIENT.fetch_rating_history(username))


def print_funnel_diagnostics(active_profiles: list[dict], now_ms: float):
    """Print population counts across exploratory thresholds to diagnose bottlenecks."""
    ages, elos, rds = [], [], []
    missing_age, missing_elo = 0, 0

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
    print(f"    Age <= 180d         : {sum(1 for a in ages if a <= 180)}")
    print(f"    Age <= 365d         : {sum(1 for a in ages if a <= 365)}")
    print(f"    Best Elo >= 2000    : {sum(1 for e in elos if e >= 2000)}")
    print(f"    Best Elo >= 1600    : {sum(1 for e in elos if e >= 1600)}")
    print(f"    High RD (>= 110)    : {sum(1 for r in rds if r >= 110)}")
    print(f"    Missing age / Elo   : {missing_age} / {missing_elo}\n")


def classify_players(
    profiles: list[dict],
    existing_suspects: set[str],
    existing_controls: set[str],
    existing_control_quotas: tuple[dict[str, int], dict[str, int], dict[tuple[str, str], int]] | None = None,
) -> dict:
    """Select suspect_0 via behavioral anomaly + rating spikes, and control_0 from stable players."""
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

        pts, reasons, has_anomaly = score_profile_base(sig)
        age_ok = sig["age_days"] is not None and sig["age_days"] <= 365
        elo_ok = sig["best_elo"] >= 1600

        if has_anomaly or age_ok or elo_ok:
            candidates.append((pts, uname, sig, reasons, has_anomaly))

    candidates.sort(key=lambda c: (c[0], c[2]["best_elo"]), reverse=True)
    history_pool = candidates[:350]
    scored_suspects = []

    if need_suspects > 0 and history_pool:
        print(f"[*] Pass 1: Scoring up to {len(history_pool)} candidates (30d/90d Elo gains + profile signals)...")
        for base_pts, uname, sig, reasons, has_anomaly in tqdm_spinner(history_pool, desc="Scoring candidates"):
            gain_30d, gain_90d = fetch_elo_gains(uname)
            pts = base_pts
            item_reasons = list(reasons)
            has_spike = False

            if gain_30d >= 100:
                pts += 2
                has_spike = True
                item_reasons.append(f"+{gain_30d}@30d")
            elif gain_30d >= 75:
                pts += 1
                has_spike = True
                item_reasons.append(f"+{gain_30d}@30d")

            if gain_90d >= 150:
                pts += 2
                has_spike = True
                item_reasons.append(f"+{gain_90d}@90d")

            # Require a real behavioral anomaly or rating spike so clean high-Elo masters are never auto-flagged
            if pts >= SUSPECT_SCORE_THRESHOLD and (has_anomaly or has_spike):
                scored_suspects.append((pts, uname, sig, item_reasons))

    scored_suspects.sort(key=lambda x: (x[0], x[2]["best_elo"]), reverse=True)
    for pts, uname, sig, item_reasons in scored_suspects[:need_suspects]:
        buckets["suspect_0"].append(uname)
        print(f"    [SUSPECT_0 score={pts}] {uname} (Elo: {sig['best_elo']}, {', '.join(item_reasons)})")

    selected_suspect_set = {u.lower() for u in buckets["suspect_0"]}
    if existing_control_quotas is not None:
        sp_c, hi_c, cell_c = existing_control_quotas
        control_speed_counts = {"blitz": int(sp_c.get("blitz", 0)), "rapid": int(sp_c.get("rapid", 0))}
        control_high_elo_counts = {"blitz": int(hi_c.get("blitz", 0)), "rapid": int(hi_c.get("rapid", 0))}
        control_cell_counts: dict[tuple[str, str], int] = dict(cell_c)
    else:
        control_speed_counts = {"blitz": 0, "rapid": 0}
        control_high_elo_counts = {"blitz": 0, "rapid": 0}
        control_cell_counts = {}
    control_speed_map: dict[str, str] = {}

    min_high_elo = max(0, int(globals().get("MIN_HIGH_ELO_PER_SPEED", 0)))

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
        if age is None or age <= 180 or sig["total_games"] < 25:
            continue

        perfs = p.get("perfs", {})
        # Evaluate eligibility per speed so control_0 matches cheater_1 across (speed, elo_bracket)
        speed_options = []
        for sp in ("rapid", "blitz"):
            sp_target = CONTROL_SPEED_TARGETS[sp]
            if control_speed_counts[sp] >= sp_target:
                continue
            sp_perf = perfs.get(sp, {})
            sp_games = sp_perf.get("games", 0) or 0
            sp_elo = sp_perf.get("rating", 0) or 0
            sp_rd = sp_perf.get("rd", 999) or 999
            sp_prov = bool(sp_perf.get("prov", False))
            if sp_games >= 15 and 1000 <= sp_elo <= 2900 and sp_rd < 100 and not sp_prov:
                bracket = get_elo_bracket(sp_elo)
                is_high = bracket in HIGH_ELO_BRACKETS
                # Reserve remaining slots for 2100_2399 / 2400_plus when min_high_elo_per_speed is set
                rem_slots = sp_target - control_speed_counts[sp]
                rem_high_needed = max(0, min_high_elo - control_high_elo_counts[sp])
                if not is_high and rem_slots <= rem_high_needed:
                    continue
                if control_cell_counts.get((sp, bracket), 0) < CONTROL_BRACKET_CAP:
                    priority = (0 if (is_high and rem_high_needed > 0) else 1, control_speed_counts[sp], control_cell_counts.get((sp, bracket), 0))
                    speed_options.append((priority, sp, bracket, is_high))

        if not speed_options:
            continue

        speed_options.sort()
        _, chosen_sp, chosen_bracket, chosen_high = speed_options[0]
        buckets["control_0"].append(uname)
        control_speed_counts[chosen_sp] += 1
        if chosen_high:
            control_high_elo_counts[chosen_sp] += 1
        control_cell_counts[(chosen_sp, chosen_bracket)] = control_cell_counts.get((chosen_sp, chosen_bracket), 0) + 1
        control_speed_map[uname] = chosen_sp

    buckets["_control_speed_map"] = control_speed_map
    return buckets


def fetch_high_elo_leaderboard_users() -> list[str]:
    """Fetch top-200 Blitz and Rapid leaderboard usernames to ensure 2100+/2400+ control coverage."""
    users = []
    seen = set()
    for sp in ("blitz", "rapid"):
        resp = CLIENT.get(f"{API_BASE}/player/top/200/{sp}", headers={"Accept": "application/json"})
        if resp is None or resp.status_code != 200:
            continue
        try:
            for item in resp.json().get("users", []):
                uname = item.get("username")
                if uname and uname.lower() not in seen:
                    seen.add(uname.lower())
                    users.append(uname)
        except (ValueError, AttributeError):
            continue
    return users


# ------------------------------------------------------------------------------
# 3. PGN DOWNLOADER & MAIN
# ------------------------------------------------------------------------------
def download_user_pgns(username: str, label_prefix: str, perf_type: str = "blitz,rapid") -> bool:
    """Download recent Blitz/Rapid games with clock timestamps (%clk)."""
    filepath = os.path.join(RAW_DIR, f"{label_prefix}_{username}.pgn")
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
    parser = argparse.ArgumentParser(description="Fetch matched Lichess control_0 and suspect_0 cohorts.")
    parser.add_argument("--controls", type=int, default=100, help="Target total control_0 accounts (split 50/50 Blitz/Rapid).")
    parser.add_argument("--suspects", type=int, default=80, help="Target total suspect_0 accounts.")
    parser.add_argument("--min-high-elo-per-speed", type=int, default=0, help="Reserved minimum 2100_2399/2400_plus controls per speed.")
    parser.add_argument("--bracket-cap", type=int, default=None, help="Max controls per (speed, elo_bracket) cell.")
    parser.add_argument("--max-tournaments", type=int, default=60, help="Recent Blitz/Rapid tournaments to scan.")
    parser.add_argument("--games-per-user", type=int, default=30, help="Max recent games to download per player.")
    return parser


def main(argv: list[str] | None = None):
    global GAMES_PER_USER, CONTROL_BRACKET_CAP, MIN_HIGH_ELO_PER_SPEED
    args = build_arg_parser().parse_args(argv)

    TARGET_COUNTS["control_0"] = max(2, int(args.controls))
    TARGET_COUNTS["suspect_0"] = max(0, int(args.suspects))
    half = TARGET_COUNTS["control_0"] // 2
    CONTROL_SPEED_TARGETS["blitz"] = half
    CONTROL_SPEED_TARGETS["rapid"] = TARGET_COUNTS["control_0"] - half
    GAMES_PER_USER = max(1, int(args.games_per_user))
    MIN_HIGH_ELO_PER_SPEED = max(0, int(args.min_high_elo_per_speed))
    CONTROL_BRACKET_CAP = (
        max(1, int(args.bracket_cap))
        if args.bracket_cap is not None
        else max(18, (half // 3) + 2)
    )

    print("[+] LICHESS_TOKEN loaded from .env/env." if LICHESS_TOKEN else "[!] Warning: LICHESS_TOKEN not set.")

    existing_suspects, existing_controls = get_existing_counts()
    if len(existing_suspects) >= TARGET_COUNTS["suspect_0"] and len(existing_controls) >= TARGET_COUNTS["control_0"]:
        print(f"[*] Already have {len(existing_suspects)} suspect_0 and {len(existing_controls)} control_0 on disk. Skipping.")
        return

    usernames = get_recent_tournament_players(max_tournaments=args.max_tournaments)
    if MIN_HIGH_ELO_PER_SPEED > 0:
        lb_users = fetch_high_elo_leaderboard_users()
        seen_u = {u.lower() for u in usernames}
        usernames.extend(u for u in lb_users if u.lower() not in seen_u)
        print(f"[+] Added {len(lb_users)} leaderboard candidates for 2100+/2400+ control targeting.")

    existing_control_quotas = summarize_existing_pgn_quotas(RAW_DIR, ("control_0_", "legit_"))
    print(f"[*] Existing on-disk control_0 quotas: speed={existing_control_quotas[0]}, high_elo={existing_control_quotas[1]}")
    profiles = fetch_users_batch(usernames)
    buckets = classify_players(
        profiles,
        existing_suspects,
        existing_controls,
        existing_control_quotas=existing_control_quotas,
    )
    control_speed_map = buckets.pop("_control_speed_map", {})

    print("\n[*] New Players Selected:")
    for k, v in buckets.items():
        print(f"    - {k}: +{len(v)} players")

    saved_counts = {k: 0 for k in buckets}
    for label, users in buckets.items():
        if users:
            for u in tqdm_spinner(users, desc=f"Downloading {label}"):
                perf = control_speed_map.get(u, "blitz,rapid") if label == "control_0" else "blitz,rapid"
                if download_user_pgns(u, label, perf_type=perf):
                    saved_counts[label] += 1
                time.sleep(0.8)

    print(f"\n[OK] Saved PGNs -> suspect_0: +{saved_counts['suspect_0']}, control_0: +{saved_counts['control_0']}. Ready for 01b / 02.")


if __name__ == "__main__":
    main()
