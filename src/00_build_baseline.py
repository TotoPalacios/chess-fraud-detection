import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from urllib.parse import quote
import numpy as np
import pandas as pd
from tqdm import tqdm

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from chess_fairplay.config import (
    BASELINE_JSON,
    BLUNDER_WP_LOSS_THRESHOLD,
    CP_LOSS_CAP,
    DATA_REF_DIR,
    DEFAULT_WORKERS,
    ELO_BRACKETS,
    MULTIPV,
    NODE_LIMIT,
    OPENING_PLY_CUTOFF,
    WP_LOSS_CAP,
    load_lichess_token,
    resolve_stockfish_path,
)
from chess_fairplay.engine import (
    evaluate_baseline_game,
    evaluate_baseline_games_parallel,
    get_elo_bracket,
    parse_clock,
    parse_increment,
    score_to_cp,
    split_pgn_texts,
)
from chess_fairplay.lichess_client import API_BASE, LichessClient, iter_pgn_games
from chess_fairplay.scoring import compute_robust_pacing_metrics


# ==============================================================================
# CONFIGURATION
# ==============================================================================

REF_DIR = str(DATA_REF_DIR)
PGN_FILES = {
    "blitz": os.path.join(REF_DIR, "baseline_blitz_5k.pgn"),
    "rapid": os.path.join(REF_DIR, "baseline_rapid_5k.pgn"),
}
LOW_ELO_PGN_FILES = {
    "blitz": os.path.join(REF_DIR, "baseline_blitz_low_elo.pgn"),
    "rapid": os.path.join(REF_DIR, "baseline_rapid_low_elo.pgn"),
}
MID_HIGH_ELO_PGN_FILES = {
    "blitz": os.path.join(REF_DIR, "baseline_blitz_2100_2399.pgn"),
    "rapid": os.path.join(REF_DIR, "baseline_rapid_2100_2399.pgn"),
}
HIGH_ELO_PGN_FILES = {
    "blitz": os.path.join(REF_DIR, "baseline_blitz_high_elo.pgn"),
    "rapid": os.path.join(REF_DIR, "baseline_rapid_high_elo.pgn"),
}

OUT_JSON = str(BASELINE_JSON)

TARGET_PER_SPEED = 5000
TARGET_LOW_ELO_PER_SPEED = 500
TARGET_MID_HIGH_ELO_PER_SPEED = 250
TARGET_HIGH_ELO_PER_SPEED = 250
MIN_BASELINE_ELO = 800
MAX_GAMES_PER_USER = 50
MIN_PLAYER_PACING_MOVES = 20

os.makedirs(REF_DIR, exist_ok=True)

ELO_TAG_REGEX = re.compile(r'\[(WhiteElo|BlackElo)\s+"(\d+)"\]')
EXCLUDED_TITLES = {"BOT"}

CLIENT = LichessClient(min_interval=0.6)


# ==============================================================================
# 1. PGN UTILITIES
# ==============================================================================

def count_pgn_games(pgn_path: str) -> tuple[int, set]:
    """Count complete saved games and collect Lichess game IDs."""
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


def validate_pgn_game(
    game_text: str,
    *,
    min_elo: int = MIN_BASELINE_ELO,
    max_elo: int | None = None,
) -> str | None:
    """Validate a PGN game against clock, Elo range, and non-bot/non-titled requirements."""
    if "[%clk" not in game_text:
        return None

    for title in EXCLUDED_TITLES:
        if f'Title "{title}"' in game_text:
            return None

    site_match = re.search(r'\[Site\s+"([^"]+)"\]', game_text)
    if not site_match:
        return None

    elos = [int(match[1]) for match in ELO_TAG_REGEX.findall(game_text)]
    if len(elos) != 2 or min(elos) < min_elo:
        return None
    if max_elo is not None and min(elos) > max_elo:
        return None

    return site_match.group(1)


# ==============================================================================
# 2. CANDIDATE COLLECTION & DOWNLOADS
# ==============================================================================

def collect_candidate_users(tourney_ids: list[str], speed: str, *, min_elo: int = MIN_BASELINE_ELO, max_elo: int | None = None) -> list[str]:
    """Collect candidate players from tournament standings and speed leaderboards."""
    candidates = []
    seen_users = set()

    def add_user(username: str):
        if username and username not in seen_users:
            seen_users.add(username)
            candidates.append(username)

    for tid in tourney_ids:
        for player in CLIENT.fetch_tournament_results(tid, nb=300):
            rating = player.get("rating", 0) or 0
            if rating >= min_elo and (max_elo is None or rating <= max_elo):
                add_user(player.get("username"))

    if max_elo is None:
        resp = CLIENT.get(f"{API_BASE}/player/top/200/{speed}", headers={"Accept": "application/json"})
        if resp is not None and resp.status_code == 200:
            try:
                for player in resp.json().get("users", []):
                    rating = player.get("perfs", {}).get(speed, {}).get("rating", 0) or 0
                    if rating >= min_elo:
                        add_user(player.get("username"))
            except (ValueError, AttributeError):
                pass

    random.Random(42).shuffle(candidates)
    print(f"[*] {speed.upper()}: {len(candidates):,} candidate players.")
    return candidates


def download_user_games(
    username: str,
    speed: str,
    out_f,
    seen_game_ids: set,
    current_count: int,
    target_count: int,
    pbar,
    *,
    min_elo: int = MIN_BASELINE_ELO,
    max_elo: int | None = None,
) -> int:
    """Download eligible games from an individual player."""
    if current_count >= target_count:
        return current_count

    safe_user = quote(username.strip(), safe="")
    response = CLIENT.get(
        f"{API_BASE}/games/user/{safe_user}",
        params={
            "max": MAX_GAMES_PER_USER,
            "perfType": speed,
            "clocks": "true",
            "evals": "false",
            "opening": "false",
            "rated": "true",
        },
        headers={"Accept": "application/x-chess-pgn"},
        stream=True,
    )
    if response is None or response.status_code != 200:
        if response is not None:
            response.close()
        return current_count

    try:
        for game_text in iter_pgn_games(response):
            if current_count >= target_count:
                break
            gid = validate_pgn_game(game_text, min_elo=min_elo, max_elo=max_elo)
            if gid is None or gid in seen_game_ids:
                continue
            seen_game_ids.add(gid)
            out_f.write(game_text)
            out_f.flush()
            current_count += 1
            pbar.update(1)
    finally:
        response.close()

    return current_count


def download_low_elo_supplement(target_per_speed: int = TARGET_LOW_ELO_PER_SPEED, force: bool = False) -> None:
    """Download supplementary <1500 Elo games so under_1200 and 1200_1499 brackets are calibrated out-of-sample."""
    need_any = force
    for speed, path in LOW_ELO_PGN_FILES.items():
        if force and os.path.exists(path):
            os.remove(path)
        c, _ = count_pgn_games(path)
        if c < target_per_speed:
            need_any = True

    if not need_any:
        print("[*] Supplementary <1500 baseline PGNs already complete.")
        return

    print("[*] Fetching Lichess tournaments for <1500 Elo baseline supplement...")
    data = CLIENT.fetch_tournaments()
    all_tourneys = data.get("finished", []) + data.get("started", [])
    tourneys_by_speed = {"blitz": [], "rapid": []}

    for t in all_tourneys:
        speed = (t.get("perf") or {}).get("key")
        if speed not in tourneys_by_speed:
            continue
        max_r = (t.get("maxRating") or {}).get("rating", 9999)
        # Prioritize capped tournaments (<=1500 or <=1700) first, then open tournaments
        tourneys_by_speed[speed].append((0 if max_r <= 1500 else (1 if max_r <= 1700 else 2), t["id"]))

    for speed in ("blitz", "rapid"):
        path = LOW_ELO_PGN_FILES[speed]
        count, seen_ids = count_pgn_games(path)
        if count >= target_per_speed:
            continue

        ordered_tids = [tid for _, tid in sorted(tourneys_by_speed[speed], key=lambda x: x[0])][:15]
        pbar = tqdm(total=target_per_speed, initial=count, desc=f"Low-Elo {speed:<5}", unit="games")

        with open(path, "a", encoding="utf-8") as out_f:
            under_1200_target = min(target_per_speed, max(220, target_per_speed // 2))
            for tid in ordered_tids:
                if count >= target_per_speed:
                    break
                resp = CLIENT.get(
                    f"{API_BASE}/tournament/{tid}/games",
                    params={"clocks": "true", "evals": "false", "opening": "false"},
                    headers={"Accept": "application/x-chess-pgn"},
                    stream=True,
                )
                if resp is None or resp.status_code != 200:
                    if resp is not None:
                        resp.close()
                    continue
                try:
                    for game_text in iter_pgn_games(resp):
                        if count >= target_per_speed:
                            break
                        cap_elo = 1199 if count < under_1200_target else 1499
                        gid = validate_pgn_game(game_text, min_elo=MIN_BASELINE_ELO, max_elo=cap_elo)
                        if gid is None or gid in seen_ids:
                            continue
                        seen_ids.add(gid)
                        out_f.write(game_text)
                        out_f.flush()
                        count += 1
                        pbar.update(1)
                finally:
                    resp.close()

            if count < target_per_speed:
                cands = collect_candidate_users(ordered_tids[:8], speed, min_elo=MIN_BASELINE_ELO, max_elo=1499)
                for username in cands[:60]:
                    if count >= target_per_speed:
                        break
                    cap_elo = 1199 if count < under_1200_target else 1499
                    count = download_user_games(
                        username, speed, out_f, seen_ids, count, target_per_speed, pbar,
                        min_elo=MIN_BASELINE_ELO, max_elo=cap_elo,
                    )

        pbar.close()
        print(f"[*] Low-Elo {speed.upper()} supplement: {count:,}/{target_per_speed:,} games.")


def download_mid_high_elo_supplement(target_per_speed: int = TARGET_MID_HIGH_ELO_PER_SPEED, force: bool = False) -> None:
    """Download supplementary 2100_2399 games so Rapid/Blitz 2100_2399 brackets clear 3,000+ scorable moves."""
    need_any = force
    for speed, path in MID_HIGH_ELO_PGN_FILES.items():
        if force and os.path.exists(path):
            os.remove(path)
        c, _ = count_pgn_games(path)
        if c < target_per_speed:
            need_any = True
    if not need_any:
        print("[*] Supplementary 2100_2399 baseline PGNs already complete.")
        return

    data = CLIENT.fetch_tournaments()
    all_tourneys = data.get("finished", []) + data.get("started", [])
    for speed in ("blitz", "rapid"):
        path = MID_HIGH_ELO_PGN_FILES[speed]
        count, seen_ids = count_pgn_games(path)
        if count >= target_per_speed:
            continue
        tids = [t["id"] for t in all_tourneys if (t.get("perf") or {}).get("key") == speed][:15]
        cands = collect_candidate_users(tids, speed, min_elo=2100, max_elo=2399)
        pbar = tqdm(total=target_per_speed, initial=count, desc=f"2100-2399 {speed:<5}", unit="games")
        with open(path, "a", encoding="utf-8") as out_f:
            for tid in tids:
                if count >= target_per_speed:
                    break
                resp = CLIENT.get(
                    f"{API_BASE}/tournament/{tid}/games",
                    params={"clocks": "true", "evals": "false", "opening": "false"},
                    headers={"Accept": "application/x-chess-pgn"},
                    stream=True,
                )
                if resp is None or resp.status_code != 200:
                    if resp is not None:
                        resp.close()
                    continue
                try:
                    for game_text in iter_pgn_games(resp):
                        if count >= target_per_speed:
                            break
                        gid = validate_pgn_game(game_text, min_elo=2100, max_elo=2399)
                        if gid is None or gid in seen_ids:
                            continue
                        seen_ids.add(gid)
                        out_f.write(game_text)
                        out_f.flush()
                        count += 1
                        pbar.update(1)
                finally:
                    resp.close()
            for username in cands[:60]:
                if count >= target_per_speed:
                    break
                count = download_user_games(
                    username, speed, out_f, seen_ids, count, target_per_speed, pbar,
                    min_elo=2100, max_elo=2399,
                )
        pbar.close()
        print(f"[*] 2100_2399 {speed.upper()} supplement: {count:,}/{target_per_speed:,} games.")


def download_high_elo_supplement(target_per_speed: int = TARGET_HIGH_ELO_PER_SPEED, force: bool = False) -> None:
    """Download supplementary >=2400 Elo games (including titled human players) so 2400_plus has 3,000+ scorable moves."""
    for speed in ("blitz", "rapid"):
        path = HIGH_ELO_PGN_FILES[speed]
        if force and os.path.exists(path):
            os.remove(path)
        count, seen_ids = count_pgn_games(path)
        if count >= target_per_speed:
            print(f"[*] High-Elo {speed.upper()} supplement already complete ({count:,} games).")
            continue

        resp = CLIENT.get(f"{API_BASE}/player/top/200/{speed}", headers={"Accept": "application/json"})
        cands = []
        if resp is not None and resp.status_code == 200:
            try:
                for player in resp.json().get("users", []):
                    rating = player.get("perfs", {}).get(speed, {}).get("rating", 0) or 0
                    title = player.get("title", "")
                    if rating >= 2400 and title not in EXCLUDED_TITLES and player.get("username"):
                        cands.append(player["username"])
            except (ValueError, AttributeError):
                pass

        random.Random(42).shuffle(cands)
        pbar = tqdm(total=target_per_speed, initial=count, desc=f"High-Elo {speed:<5}", unit="games")
        with open(path, "a", encoding="utf-8") as out_f:
            for username in cands:
                if count >= target_per_speed:
                    break
                count = download_user_games(
                    username, speed, out_f, seen_ids, count, target_per_speed, pbar,
                    min_elo=2400,
                )
        pbar.close()
        print(f"[*] High-Elo {speed.upper()} supplement: {count:,}/{target_per_speed:,} games.")


def download_all_speeds(force: bool = False, target_per_speed: int = TARGET_PER_SPEED) -> int:
    """Retrieve tournament metadata and download both main baseline datasets."""
    if not force:
        b_count, _ = count_pgn_games(PGN_FILES["blitz"])
        r_count, _ = count_pgn_games(PGN_FILES["rapid"])
        if b_count >= target_per_speed and r_count >= target_per_speed:
            print(f"[*] Main baseline PGNs already complete: {b_count + r_count:,} games.")
            return b_count + r_count

    print("[*] Fetching Lichess tournament metadata...")
    data = CLIENT.fetch_tournaments()
    all_tourneys = data.get("finished", []) + data.get("started", [])
    tourneys_by_speed = {"blitz": [], "rapid": []}

    for tournament in all_tourneys:
        speed = (tournament.get("perf") or {}).get("key")
        if speed in tourneys_by_speed:
            tourneys_by_speed[speed].append(tournament["id"])

    totals = {}
    for speed in ("blitz", "rapid"):
        pgn_path = PGN_FILES[speed]
        if force and os.path.exists(pgn_path):
            os.remove(pgn_path)
        count, seen_ids = count_pgn_games(pgn_path)
        if count >= target_per_speed:
            totals[speed] = count
            continue

        pbar = tqdm(total=target_per_speed, initial=count, desc=f"Downloading {speed:<5}", unit="games")
        with open(pgn_path, "a", encoding="utf-8") as out_f:
            for tid in tourneys_by_speed[speed]:
                if count >= target_per_speed:
                    break
                resp = CLIENT.get(
                    f"{API_BASE}/tournament/{tid}/games",
                    params={"clocks": "true", "evals": "false", "opening": "false"},
                    headers={"Accept": "application/x-chess-pgn"},
                    stream=True,
                )
                if resp is None or resp.status_code != 200:
                    if resp is not None:
                        resp.close()
                    continue
                try:
                    for game_text in iter_pgn_games(resp):
                        if count >= target_per_speed:
                            break
                        gid = validate_pgn_game(game_text, min_elo=MIN_BASELINE_ELO)
                        if gid is None or gid in seen_ids:
                            continue
                        seen_ids.add(gid)
                        out_f.write(game_text)
                        out_f.flush()
                        count += 1
                        pbar.update(1)
                finally:
                    resp.close()

            if count < target_per_speed:
                cands = collect_candidate_users(tourneys_by_speed[speed], speed, min_elo=MIN_BASELINE_ELO)
                for username in cands:
                    if count >= target_per_speed:
                        break
                    count = download_user_games(
                        username, speed, out_f, seen_ids, count, target_per_speed, pbar,
                        min_elo=MIN_BASELINE_ELO,
                    )

        pbar.close()
        totals[speed] = count

    return totals["blitz"] + totals["rapid"]


# ==============================================================================
# 3. PARALLEL STOCKFISH CALIBRATION & BENCHMARK AGGREGATION
# ==============================================================================

def _compute_player_pacing_benchmarks(
    grp: pd.DataFrame,
    defaults: dict | None = None,
) -> dict:
    """Compute player-level robust pacing means and stds (winsor CV, IQR ratio, fast recapture, complexity corr)."""
    fb = defaults or {
        "winsor_time_cv_mean": 1.05,
        "winsor_time_cv_std": 0.25,
        "time_iqr_ratio_mean": 1.10,
        "time_iqr_ratio_std": 0.35,
        "fast_recapture_mean": 0.65,
        "fast_recapture_std": 0.20,
        "complexity_time_corr_mean": 0.15,
        "complexity_time_corr_std": 0.15,
    }

    cvs, iqrs, recaps, corrs = [], [], [], []
    for _, p_grp in grp.groupby("player", sort=False):
        if len(p_grp) < MIN_PLAYER_PACING_MOVES:
            continue
        m = compute_robust_pacing_metrics(p_grp)
        if not np.isnan(m["winsorized_time_cv"]):
            cvs.append(m["winsorized_time_cv"])
        if not np.isnan(m["time_iqr_ratio"]):
            iqrs.append(m["time_iqr_ratio"])
        if not np.isnan(m["fast_recapture_rate"]):
            recaps.append(m["fast_recapture_rate"])
        if not np.isnan(m["complexity_time_corr"]):
            corrs.append(m["complexity_time_corr"])

    def _agg(vals, mean_key, std_key, floor):
        if len(vals) >= 2:
            s = pd.Series(vals, dtype=float)
            return round(float(s.mean()), 4), round(max(float(s.std(ddof=1)), floor), 4)
        if len(vals) == 1:
            return round(float(vals[0]), 4), fb[std_key]
        return fb[mean_key], fb[std_key]

    cv_m, cv_s = _agg(cvs, "winsor_time_cv_mean", "winsor_time_cv_std", 0.12)
    iqr_m, iqr_s = _agg(iqrs, "time_iqr_ratio_mean", "time_iqr_ratio_std", 0.15)
    rec_m, rec_s = _agg(recaps, "fast_recapture_mean", "fast_recapture_std", 0.10)
    cor_m, cor_s = _agg(corrs, "complexity_time_corr_mean", "complexity_time_corr_std", 0.10)

    return {
        "time_cv_mean": cv_m,
        "time_cv_std": cv_s,
        "winsor_time_cv_mean": cv_m,
        "winsor_time_cv_std": cv_s,
        "time_iqr_ratio_mean": iqr_m,
        "time_iqr_ratio_std": iqr_s,
        "fast_recapture_mean": rec_m,
        "fast_recapture_std": rec_s,
        "complexity_time_corr_mean": cor_m,
        "complexity_time_corr_std": cor_s,
    }


def _summarize_group(grp: pd.DataFrame, pacing_defaults: dict | None = None) -> dict:
    """Summarize scorable accuracy, dedicated critical-position accuracy, and robust pacing stats."""
    scorable = grp[grp["is_scorable"] == 1].dropna(subset=["cp_loss", "wp_loss", "top1_match"])
    if scorable.empty:
        return {}

    capped_cp = scorable["cp_loss"].clip(upper=CP_LOSS_CAP)
    capped_wp = scorable["wp_loss"].clip(upper=WP_LOSS_CAP)
    crit = scorable[scorable["is_critical"] == 1]

    if len(crit) >= 20:
        crit_mean = round(float(crit["top1_match"].mean()), 4)
        crit_std = round(max(float(crit["top1_match"].std(ddof=1)), 0.05), 4)
    else:
        crit_mean = round(float(scorable["top1_match"].mean()), 4)
        crit_std = round(max(float(scorable["top1_match"].std(ddof=1)), 0.05), 4)

    blunders = (scorable["wp_loss"] > BLUNDER_WP_LOSS_THRESHOLD).astype(float)
    blunder_mean = round(float(blunders.mean()), 4)
    blunder_std = round(max(float(blunders.std(ddof=1)), 0.05), 4) if len(blunders) > 1 else 0.10

    pacing = _compute_player_pacing_benchmarks(grp, defaults=pacing_defaults)

    return {
        "sample_moves": int(len(scorable)),
        "total_moves": int(len(grp)),
        "critical_sample_moves": int(len(crit)),
        "cp_loss_mean": round(float(scorable["cp_loss"].mean()), 3),
        "cp_loss_std": round(float(scorable["cp_loss"].std(ddof=1)), 3) if len(scorable) > 1 else 50.0,
        "capped_cp_loss_mean": round(float(capped_cp.mean()), 3),
        "capped_cp_loss_std": round(float(capped_cp.std(ddof=1)), 3) if len(scorable) > 1 else 30.0,
        "wp_loss_mean": round(float(scorable["wp_loss"].mean()), 3),
        "wp_loss_std": round(float(scorable["wp_loss"].std(ddof=1)), 3) if len(scorable) > 1 else 8.0,
        "capped_wp_loss_mean": round(float(capped_wp.mean()), 3),
        "capped_wp_loss_std": round(float(capped_wp.std(ddof=1)), 3) if len(scorable) > 1 else 7.0,
        "top1_mean": round(float(scorable["top1_match"].mean()), 4),
        "top1_std": round(float(scorable["top1_match"].std(ddof=1)), 4) if len(scorable) > 1 else 0.48,
        "critical_top1_mean": crit_mean,
        "critical_top1_std": crit_std,
        "blunder_rate_mean": blunder_mean,
        "blunder_rate_std": blunder_std,
        "move_time_mean": round(float(grp["move_time"].mean()), 3),
        "move_time_std": round(float(grp["move_time"].std(ddof=1)), 3) if len(grp) > 1 else 5.0,
        **pacing,
    }


_POOL_MEAN_STD_SPECS = (
    ("cp_loss_mean", "cp_loss_std", "sample_moves", 3),
    ("capped_cp_loss_mean", "capped_cp_loss_std", "sample_moves", 3),
    ("wp_loss_mean", "wp_loss_std", "sample_moves", 3),
    ("capped_wp_loss_mean", "capped_wp_loss_std", "sample_moves", 3),
    ("top1_mean", "top1_std", "sample_moves", 4),
    ("critical_top1_mean", "critical_top1_std", "critical_sample_moves", 4),
    ("blunder_rate_mean", "blunder_rate_std", "sample_moves", 4),
    ("move_time_mean", "move_time_std", "total_moves", 3),
    ("time_cv_mean", "time_cv_std", "total_moves", 4),
    ("winsor_time_cv_mean", "winsor_time_cv_std", "total_moves", 4),
    ("time_iqr_ratio_mean", "time_iqr_ratio_std", "total_moves", 4),
    ("fast_recapture_mean", "fast_recapture_std", "total_moves", 4),
    ("complexity_time_corr_mean", "complexity_time_corr_std", "total_moves", 4),
)


def pool_cell_stats(old: dict, new: dict) -> dict:
    """Pool two bracket summary dicts via exact sample-weighted moment combination (never overwriting)."""
    if not old:
        return dict(new)
    if not new:
        return dict(old)

    pooled = {
        "sample_moves": int(old.get("sample_moves", 0)) + int(new.get("sample_moves", 0)),
        "total_moves": int(old.get("total_moves", 0)) + int(new.get("total_moves", 0)),
        "critical_sample_moves": int(old.get("critical_sample_moves", 0)) + int(new.get("critical_sample_moves", 0)),
    }
    for mk, sk, wk, ndigits in _POOL_MEAN_STD_SPECS:
        has_old = mk in old and sk in old
        has_new = mk in new and sk in new
        if has_old and has_new:
            w1 = float(old.get(wk, 0))
            w2 = float(new.get(wk, 0))
            wsum = w1 + w2
            if wsum <= 0:
                pooled[mk] = new[mk]
                pooled[sk] = new[sk]
                continue
            m1, s1 = float(old[mk]), float(old[sk])
            m2, s2 = float(new[mk]), float(new[sk])
            m = (w1 * m1 + w2 * m2) / wsum
            var = (w1 * (s1 ** 2 + (m1 - m) ** 2) + w2 * (s2 ** 2 + (m2 - m) ** 2)) / wsum
            pooled[mk] = round(m, ndigits)
            pooled[sk] = round(float(np.sqrt(max(var, 0.0))), ndigits)
        elif has_new:
            pooled[mk] = new[mk]
            pooled[sk] = new[sk]
        elif has_old:
            pooled[mk] = old[mk]
            pooled[sk] = old[sk]
    return pooled


def recompute_global_from_brackets(speed_dict: dict) -> dict:
    """Recompute a speed's 'global' benchmark as the exact sample-weighted aggregate across its Elo brackets."""
    cells = [speed_dict[br] for br in ELO_BRACKETS if br in speed_dict]
    if not cells:
        return speed_dict.get("global", {})
    agg = dict(cells[0])
    for c in cells[1:]:
        agg = pool_cell_stats(agg, c)
    return agg


def _extract_site_id(game_text: str) -> str:
    """Extract normalized Lichess Site game ID (or tail) from raw PGN text."""
    m = re.search(r'\[Site\s+"([^"]+)"\]', game_text)
    if not m:
        return ""
    clean = m.group(1).strip().rstrip("/")
    if not clean or clean in ("?", "Chess.com"):
        return ""
    if "lichess.org/" in clean.lower():
        parts = [p for p in clean.split("/") if p]
        if parts and parts[-1].lower() in ("white", "black") and len(parts) >= 2:
            return parts[-2]
        if parts:
            return parts[-1]
    return clean.split("/")[-1].split("?")[0]


def _load_games_for_calibration(max_games_per_speed: int | None = None) -> dict[str, list[str]]:
    """Read main, low-Elo, 2100_2399, and high-Elo supplementary PGN files into per-speed game lists."""
    speed_games: dict[str, list[str]] = {"blitz": [], "rapid": []}
    for speed in ("blitz", "rapid"):
        supp_games = []
        for supp_map in (LOW_ELO_PGN_FILES, MID_HIGH_ELO_PGN_FILES, HIGH_ELO_PGN_FILES):
            supp_path = supp_map[speed]
            if os.path.exists(supp_path):
                with open(supp_path, "r", encoding="utf-8", errors="replace") as f:
                    supp_games.extend(split_pgn_texts(f.read()))

        main_games = []
        main_path = PGN_FILES[speed]
        if os.path.exists(main_path):
            with open(main_path, "r", encoding="utf-8", errors="replace") as f:
                main_games = split_pgn_texts(f.read())

        if max_games_per_speed is not None:
            # Always keep all edge-bracket supplement games first, then sample main games deterministically
            rem = max(0, max_games_per_speed - len(supp_games))
            if len(main_games) > rem:
                rng = random.Random(42)
                main_games = rng.sample(main_games, rem)

        speed_games[speed] = supp_games + main_games

    return speed_games


def calibrate_from_pgns(
    *,
    max_games_per_speed: int | None = None,
    workers: int = DEFAULT_WORKERS,
    node_limit: int = NODE_LIMIT,
    multipv: int = MULTIPV,
    eval_cache_path: str | Path | None = None,
):
    """Evaluate baseline PGN games in parallel across N x (Threads=1, Hash=64) Stockfish workers."""
    speed_games = _load_games_for_calibration(max_games_per_speed=max_games_per_speed)
    total_games = sum(len(v) for v in speed_games.values())
    if total_games == 0:
        raise RuntimeError("No baseline PGN games found to calibrate.")

    calibrated_ids = sorted({
        gid
        for games in speed_games.values()
        for g_text in games
        if (gid := _extract_site_id(g_text))
    })

    engine_path = resolve_stockfish_path()
    print(
        f"\n[*] Starting parallel Stockfish calibration on {total_games:,} games "
        f"({workers} workers, {node_limit:,} nodes, MultiPV={multipv}, ply>{OPENING_PLY_CUTOFF})."
    )

    pbar = tqdm(total=total_games, desc="Calibrating games", unit="game")
    t0 = time.perf_counter()
    rows = evaluate_baseline_games_parallel(
        speed_games,
        engine_path,
        min_elo=MIN_BASELINE_ELO,
        node_limit=node_limit,
        multipv=multipv,
        opening_ply=OPENING_PLY_CUTOFF,
        workers=workers,
        chunk_size=20,
        progress_callback=pbar.update,
        eval_cache_path=eval_cache_path,
    )
    pbar.close()
    dt = time.perf_counter() - t0
    print(f"[*] Calibration finished in {dt:.1f}s ({len(rows):,} total moves).")

    if not rows:
        raise RuntimeError("No valid moves were collected during calibration.")

    df = pd.DataFrame(rows)
    stats = {"control_0": {}}

    # Compute global benchmarks per speed first so sparse brackets inherit sane pacing fallbacks
    global_pacing = {}
    for speed, grp in df.groupby("speed"):
        summary = _summarize_group(grp)
        if not summary:
            continue
        stats["control_0"].setdefault(speed, {})["global"] = summary
        global_pacing[speed] = {
            k: summary[k]
            for k in (
                "winsor_time_cv_mean",
                "winsor_time_cv_std",
                "time_iqr_ratio_mean",
                "time_iqr_ratio_std",
                "fast_recapture_mean",
                "fast_recapture_std",
                "complexity_time_corr_mean",
                "complexity_time_corr_std",
            )
        }

    # Compute expanded 6-tier Elo bracket benchmarks
    for (speed, bracket), grp in df.groupby(["speed", "elo_bracket"]):
        summary = _summarize_group(grp, pacing_defaults=global_pacing.get(speed))
        if summary:
            stats["control_0"].setdefault(speed, {})[bracket] = summary

    output = {
        "schema_version": 2,
        "node_limit": node_limit,
        "multipv": multipv,
        "opening_ply_cutoff": OPENING_PLY_CUTOFF,
        "min_elo": MIN_BASELINE_ELO,
        "total_games": total_games,
        "calibrated_game_ids": calibrated_ids,
        "benchmarks": stats,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    scorable = df[df["is_scorable"] == 1]
    print(f"\n[OK] Saved upgraded benchmark ({len(scorable):,} scorable / {len(df):,} total moves) -> {OUT_JSON}\n")
    print(
        scorable.groupby(["speed", "elo_bracket"])[["wp_loss", "cp_loss", "top1_match", "move_time"]]
        .mean()
        .round(3)
    )


def select_uncalibrated_top_up_games(
    speed_games: dict[str, list[str]],
    starved: list[tuple[str, str, int]],
    already_calibrated: set[str],
) -> tuple[dict[str, list[str]], set[str]]:
    """Filter local PGNs to games matching starved brackets that have NOT already been calibrated."""
    starved_by_speed: dict[str, set[str]] = {"blitz": set(), "rapid": set()}
    for sp, br, _ in starved:
        starved_by_speed[sp].add(br)

    targeted: dict[str, list[str]] = {"blitz": [], "rapid": []}
    new_ids: set[str] = set()
    for sp, games in speed_games.items():
        if not starved_by_speed[sp]:
            continue
        for g_text in games:
            gid = _extract_site_id(g_text)
            if not gid or gid in already_calibrated or gid in new_ids:
                continue
            elos = [int(m[1]) for m in ELO_TAG_REGEX.findall(g_text)]
            if any(get_elo_bracket(e) in starved_by_speed[sp] for e in elos):
                targeted[sp].append(g_text)
                new_ids.add(gid)
    return targeted, new_ids


def _collect_local_game_ids() -> set[str]:
    """Gather Site IDs from all existing baseline PGN files to guard legacy JSONs against double-counting."""
    ids: set[str] = set()
    for file_map in (PGN_FILES, LOW_ELO_PGN_FILES, MID_HIGH_ELO_PGN_FILES, HIGH_ELO_PGN_FILES):
        for p in file_map.values():
            if os.path.exists(p):
                _, seen = count_pgn_games(p)
                ids.update(s.strip().rstrip("/") for s in seen if s)
    return ids


def top_up_starved_cells(
    *,
    min_moves: int = 3000,
    workers: int = DEFAULT_WORKERS,
    node_limit: int = NODE_LIMIT,
    multipv: int = MULTIPV,
    eval_cache_path: str | Path | None = None,
) -> None:
    """Top up (speed, elo_bracket) cells below min_moves using strictly uncalibrated games."""
    if not os.path.exists(OUT_JSON):
        raise FileNotFoundError(f"{OUT_JSON} not found. Run 00_build_baseline.py --force first.")

    with open(OUT_JSON, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if int(payload.get("multipv", 2)) != int(multipv):
        raise ValueError(
            f"Existing baseline uses MultiPV={payload.get('multipv', 2)} != requested MultiPV={multipv}. "
            "Run with --force for a clean rebuild."
        )

    ctrl = payload.get("benchmarks", {}).get("control_0", {})
    starved = []
    missing_blunder = []
    for sp in ("blitz", "rapid"):
        for br in ELO_BRACKETS:
            cell = ctrl.get(sp, {}).get(br, {})
            n_cur = int(cell.get("sample_moves", 0))
            if n_cur < min_moves:
                starved.append((sp, br, n_cur))
            if cell and "blunder_rate_mean" not in cell:
                missing_blunder.append((sp, br))

    if missing_blunder:
        print(
            f"[!] Note: {len(missing_blunder)} existing bracket(s) in {OUT_JSON} lack blunder_rate_mean "
            "(raw move rows are not stored in baseline_stats.json). Run --force for a clean rebuild if you want "
            "all brackets populated with exact blunder_rate_mean/std."
        )

    if not starved:
        print(f"[*] All (speed, elo_bracket) cells already have >= {min_moves:,} scorable moves. Nothing to top up.")
        return

    # Exclude already-calibrated game IDs (for legacy JSONs without calibrated_game_ids, seed from local PGNs)
    already_calibrated = set(payload.get("calibrated_game_ids", []))
    if not already_calibrated:
        already_calibrated = _collect_local_game_ids()
        print(
            f"[*] Legacy baseline_stats.json has no calibrated_game_ids; excluding {len(already_calibrated):,} "
            "existing local PGN games so top-up never double-counts them."
        )

    print(f"[*] Starved cells (< {min_moves:,} moves): {starved}")
    if any(br in ("under_1200", "1200_1499") for _, br, _ in starved):
        cur_low = max(count_pgn_games(p)[0] for p in LOW_ELO_PGN_FILES.values())
        download_low_elo_supplement(target_per_speed=max(TARGET_LOW_ELO_PER_SPEED, cur_low + 250), force=False)
    if any(br == "2100_2399" for _, br, _ in starved):
        cur_mid = max(count_pgn_games(p)[0] for p in MID_HIGH_ELO_PGN_FILES.values())
        download_mid_high_elo_supplement(target_per_speed=max(TARGET_MID_HIGH_ELO_PER_SPEED, cur_mid + 200), force=False)
    if any(br == "2400_plus" for _, br, _ in starved):
        cur_high = max(count_pgn_games(p)[0] for p in HIGH_ELO_PGN_FILES.values())
        download_high_elo_supplement(target_per_speed=max(TARGET_HIGH_ELO_PER_SPEED, cur_high + 150), force=False)

    speed_games = _load_games_for_calibration(max_games_per_speed=None)
    targeted, new_ids = select_uncalibrated_top_up_games(speed_games, starved, already_calibrated)

    total_new_games = sum(len(v) for v in targeted.values())
    if total_new_games == 0:
        print("[!] No new uncalibrated games matched the starved brackets. Run with --force for a clean rebuild.")
        return

    engine_path = resolve_stockfish_path()
    print(f"[*] Evaluating {total_new_games:,} NEW uncalibrated games to pool into starved cells...")
    pbar = tqdm(total=total_new_games, desc="Top-up games", unit="game")
    rows = evaluate_baseline_games_parallel(
        targeted,
        engine_path,
        min_elo=MIN_BASELINE_ELO,
        node_limit=node_limit,
        multipv=multipv,
        opening_ply=OPENING_PLY_CUTOFF,
        workers=workers,
        chunk_size=20,
        progress_callback=pbar.update,
        eval_cache_path=eval_cache_path,
    )
    pbar.close()

    df = pd.DataFrame(rows)
    if df.empty:
        print("[!] No scorable moves produced during top-up.")
        return

    for sp, br, old_n in starved:
        grp = df[(df["speed"] == sp) & (df["elo_bracket"] == br)]
        if grp.empty:
            continue
        new_summary = _summarize_group(grp, pacing_defaults=ctrl.get(sp, {}).get("global"))
        if not new_summary:
            continue
        pooled = pool_cell_stats(ctrl.get(sp, {}).get(br, {}), new_summary)
        ctrl.setdefault(sp, {})[br] = pooled
        print(f"    {sp:5s} {br:12s}: {old_n:,} + {new_summary['sample_moves']:,} -> {pooled['sample_moves']:,} scorable moves")

    for sp in ("blitz", "rapid"):
        if sp in ctrl:
            ctrl[sp]["global"] = recompute_global_from_brackets(ctrl[sp])

    payload["total_games"] = int(payload.get("total_games", 0)) + total_new_games
    payload["calibrated_game_ids"] = sorted(already_calibrated | new_ids)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[OK] Top-up pooled cleanly (zero double-counting) and recomputed weighted global -> {OUT_JSON}")


# ==============================================================================
# 4. MAIN
# ==============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build out-of-sample Lichess fair-play statistical baseline.")
    parser.add_argument("--force", action="store_true", help="Force redownload and recalibration.")
    parser.add_argument("--calibrate-only", action="store_true", help="Skip downloading main 5k PGNs; recalibrate from local PGNs.")
    parser.add_argument("--supplement-low-elo", action="store_true", help="Download supplementary <1500 Elo games before calibrating.")
    parser.add_argument("--low-elo-target", type=int, default=TARGET_LOW_ELO_PER_SPEED, help="Supplementary <1500 games per speed.")
    parser.add_argument("--supplement-mid-high-elo", action="store_true", help="Download supplementary 2100_2399 Elo games before calibrating.")
    parser.add_argument("--mid-high-elo-target", type=int, default=TARGET_MID_HIGH_ELO_PER_SPEED, help="Supplementary 2100_2399 games per speed.")
    parser.add_argument("--supplement-high-elo", action="store_true", help="Download supplementary >=2400 Elo games before calibrating.")
    parser.add_argument("--high-elo-target", type=int, default=TARGET_HIGH_ELO_PER_SPEED, help="Supplementary >=2400 games per speed.")
    parser.add_argument("--top-up-min-moves", type=int, default=0, help="Pool NEW uncalibrated supplement moves into cells below N scorable moves and recompute global.")
    parser.add_argument("--max-games-per-speed", type=int, default=None, help="Optional cap on games evaluated per speed.")
    parser.add_argument("--multipv", type=int, default=MULTIPV, help="Stockfish MultiPV setting for baseline calibration (default 2).")
    parser.add_argument("--eval-cache", type=str, default=None, help="Optional local SQLite eval cache path.")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Number of parallel Stockfish worker processes.")
    return parser


def main(argv: list[str] | None = None):
    args = build_arg_parser().parse_args(argv)

    if args.top_up_min_moves > 0 and not args.force:
        top_up_starved_cells(
            min_moves=args.top_up_min_moves,
            workers=args.workers,
            multipv=args.multipv,
            eval_cache_path=args.eval_cache,
        )
        return

    if os.path.exists(OUT_JSON) and not args.force and not args.calibrate_only:
        print(f"[*] Existing baseline found at {OUT_JSON}. Skipping (use --force, --calibrate-only, or --top-up-min-moves).")
        return

    if not args.calibrate_only:
        dl_target = args.max_games_per_speed or TARGET_PER_SPEED
        download_all_speeds(force=args.force, target_per_speed=dl_target)

    if args.supplement_low_elo or args.force:
        download_low_elo_supplement(target_per_speed=args.low_elo_target, force=args.force)

    if args.supplement_mid_high_elo or args.force:
        download_mid_high_elo_supplement(target_per_speed=args.mid_high_elo_target, force=args.force)

    if args.supplement_high_elo or args.force:
        download_high_elo_supplement(target_per_speed=args.high_elo_target, force=args.force)

    calibrate_from_pgns(
        max_games_per_speed=args.max_games_per_speed,
        workers=args.workers,
        multipv=args.multipv,
        eval_cache_path=args.eval_cache,
    )


if __name__ == "__main__":
    main()
