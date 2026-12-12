import os
import re
import io
import sys
import math
import json
import shutil
import argparse
import requests
import chess
import chess.pgn
import chess.engine
import duckdb
import numpy as np
import pandas as pd

BASELINE_JSON = "data/reference/baseline_stats.json"
OUT_CUSTOM_CSV = "data/processed/custom_player_check.csv"

CLK_REGEX = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")
NODE_LIMIT = 12000
CP_LOSS_CAP = 150.0
MIN_EVALUATED_MOVES = 25
MAX_EFF_MOVES = 120
MAX_PEAK3_MOVES = 60.0
MIN_HISTORY_GAMES = 12
MIN_RECENT_GAMES = 6
DEFAULT_RECENT_WINDOW = 10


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


def parse_clock(comment: str) -> float | None:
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


def parse_elo(val) -> int | None:
    """safely parse player rating headers, returning none if missing or invalid."""
    try:
        elo = int(val)
        return elo if elo > 0 else None
    except (ValueError, TypeError):
        return None


def score_to_cp(score: chess.engine.PovScore, turn: chess.Color) -> int:
    pov = score.pov(turn)
    if pov.is_mate():
        mate_in = pov.mate()
        return 10000 - (abs(mate_in) * 100) if mate_in > 0 else -10000 + (abs(mate_in) * 100)
    return max(-10000, min(10000, pov.score()))


def fetch_player_pgn(username: str, max_games: int) -> str:
    url = f"https://lichess.org/api/games/user/{username}"
    params = {
        "max": max_games,
        "perfType": "blitz,rapid",
        "clocks": "true",
        "evals": "false",
        "opening": "true",
    }
    resp = requests.get(
        url,
        params=params,
        headers={"Accept": "application/x-chess-pgn", **HEADERS},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.text


def extract_player_moves(pgn_text: str, username: str, max_games: int, engine: chess.engine.SimpleEngine) -> list[dict]:
    target_user = username.lower()
    rows = []
    games_processed = 0
    stream = io.StringIO(pgn_text)

    while games_processed < max_games:
        game = chess.pgn.read_game(stream)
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

        # Lichess API returns games from newest (api_order=0) to oldest
        api_order = games_processed
        games_processed += 1
        game_id = game.headers.get("Site", "").split("/")[-1]
        time_control = game.headers.get("TimeControl", "")
        increment = parse_increment(time_control)
        date_played = game.headers.get("UTCDate", "")
        utc_time = game.headers.get("UTCTime", "")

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
                        "api_order": api_order,
                        "date": date_played,
                        "utc_time": utc_time,
                        "time_control": time_control,
                        "player": target_user,
                        "group": "custom_check",
                        "is_cheater_label": 0,
                        "player_elo": player_elo,
                        "opp_elo": opp_elo,
                        "move_number": (ply + 1) // 2,
                        "clock_seconds": clk,
                        "move_time": move_time,
                        "best_cp": best_cp,
                        "cp_loss": 0,
                        "top1_match": is_top1,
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


def load_baseline_df(json_path: str) -> pd.DataFrame:
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Baseline file not found at {json_path}. Run src/00_build_baseline.py first.")
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    control_benchmarks = payload.get("benchmarks", {}).get("control_0", {})
    rows = []
    missing_capped = False
    missing_time_cv = False
    for speed, brackets in control_benchmarks.items():
        for bracket, metrics in brackets.items():
            if "capped_cp_loss_mean" not in metrics or "capped_cp_loss_std" not in metrics:
                missing_capped = True
            if "time_cv_mean" not in metrics or "time_cv_std" not in metrics:
                missing_time_cv = True
            capped_mean = metrics.get("capped_cp_loss_mean", metrics["cp_loss_mean"])
            capped_std = metrics.get("capped_cp_loss_std", metrics["cp_loss_std"])
            rows.append({
                "speed": speed,
                "elo_bracket": bracket,
                "ref_cp_loss_mean": metrics["cp_loss_mean"],
                "ref_cp_loss_std": max(metrics["cp_loss_std"], 1.0),
                "ref_capped_cp_loss_mean": capped_mean,
                "ref_capped_cp_loss_std": max(capped_std, 1.0),
                "ref_top1_mean": metrics["top1_mean"],
                "ref_top1_std": max(metrics["top1_std"], 0.05),
                "ref_time_mean": metrics["move_time_mean"],
                "ref_time_std": max(metrics["move_time_std"], 0.5),
                "ref_time_cv_mean": metrics.get("time_cv_mean", 1.15),
                "ref_time_cv_std": max(metrics.get("time_cv_std", 0.25), 0.15),
            })
    if missing_capped:
        print("[!] Warning: baseline_stats.json lacks capped_cp_loss stats; falling back to uncapped values. Rebuild with 00_build_baseline.py --force.")
    if missing_time_cv:
        print("[!] Warning: baseline_stats.json lacks time_cv stats; falling back to fixed defaults (1.15 / 0.25). Rebuild with 00_build_baseline.py --force.")
    return pd.DataFrame(rows)


def _compute_peak3_metrics(
    games_df: pd.DataFrame,
    fallback_capped_cp: float,
    fallback_top1_pct: float,
    fallback_moves: int,
) -> dict:
    """select up to 3 strongest games (min 10 moves) matching 03_risk_scoring.py."""
    eligible = games_df[games_df["game_moves"] >= 10]
    n_elig = int(len(eligible))
    if n_elig == 0:
        return {
            "peak3_cp_loss": float(fallback_capped_cp),
            "peak3_top1_pct": float(fallback_top1_pct),
            "peak3_games": 0,
            "eligible_games": 0,
            "peak3_moves": int(fallback_moves),
        }

    top3 = eligible.sort_values(
        by=["game_capped_cp_loss", "game_top1_pct"],
        ascending=[True, False],
    ).head(3)
    return {
        "peak3_cp_loss": float(top3["game_capped_cp_loss"].mean()),
        "peak3_top1_pct": float(top3["game_top1_pct"].mean()),
        "peak3_games": int(len(top3)),
        "eligible_games": n_elig,
        "peak3_moves": int(top3["game_moves"].sum()),
    }


def _compute_cs_score(
    avg_capped_cp_loss: float,
    top1_pct: float,
    critical_top1_pct: float | None,
    time_cv: float | None,
    moves_analyzed: int,
    exp_capped_cp_loss: float,
    exp_capped_cp_loss_std: float,
    exp_top1: float,
    exp_top1_std: float,
    exp_time_cv: float = 1.15,
    exp_time_cv_std: float = 0.25,
    peak3_cp_loss: float | None = None,
    peak3_top1_pct: float | None = None,
    peak3_games: int = 0,
    eligible_games: int = 0,
    peak3_moves: int | None = None,
) -> tuple[float, float, float, float]:
    """compute cross-sectional peer comparison score aligned with 03_risk_scoring.py."""
    n_eff = min(max(int(moves_analyzed), 1), MAX_EFF_MOVES)
    se_cp = exp_capped_cp_loss_std / np.sqrt(n_eff) if exp_capped_cp_loss_std > 0 else 1.0
    se_top1 = exp_top1_std / np.sqrt(n_eff) if exp_top1_std > 0 else 0.05

    z_accuracy_cp = round((exp_capped_cp_loss - avg_capped_cp_loss) / se_cp, 2)
    z_top1_match = round(((top1_pct / 100.0) - exp_top1) / se_top1, 2)

    p3_cp = avg_capped_cp_loss if peak3_cp_loss is None else float(peak3_cp_loss)
    p3_top1 = top1_pct if peak3_top1_pct is None else float(peak3_top1_pct)
    p3_n = min(max(int(moves_analyzed if peak3_moves is None else peak3_moves), 1), MAX_PEAK3_MOVES)
    se_peak_cp = exp_capped_cp_loss_std / np.sqrt(p3_n) if exp_capped_cp_loss_std > 0 else 1.0
    se_peak_top1 = exp_top1_std / np.sqrt(p3_n) if exp_top1_std > 0 else 0.05

    if eligible_games > peak3_games and peak3_games > 0:
        order_bias = (
            np.sqrt(peak3_games)
            - 1.05
            - np.sqrt(np.log(eligible_games / peak3_games))
            - ((eligible_games - peak3_games) / (eligible_games - peak3_games + 0.5))
        )
    else:
        order_bias = 0.0

    z_peak_cp = round(((exp_capped_cp_loss - p3_cp) / se_peak_cp) - order_bias, 2)
    z_peak_top1 = round((((p3_top1 / 100.0) - exp_top1) / se_peak_top1) - order_bias, 2)

    cv_val = exp_time_cv if time_cv is None or np.isnan(time_cv) else float(time_cv)
    cv_std = max(float(exp_time_cv_std), 0.15)
    robotic_pacing = round(float(np.clip(((exp_time_cv - cv_val) / cv_std) * 3.0, 0.0, 10.0)), 2)

    crit_val = top1_pct if critical_top1_pct is None or np.isnan(critical_top1_pct) else float(critical_top1_pct)
    pacing_weight = 2.0 if (z_accuracy_cp > 0.5 or z_peak_cp > 1.0) else 0.4

    raw_cs = (
        (max(0.0, z_accuracy_cp) * 4.5)
        + (max(0.0, z_top1_match) * 4.5)
        + (max(0.0, z_peak_cp) * 2.5)
        + (max(0.0, z_peak_top1) * 2.5)
        + (max(0.0, crit_val - (exp_top1 * 100.0)) * 0.9)
        + (robotic_pacing * pacing_weight)
    )
    cs_score = round(float(np.clip(raw_cs, 0.0, 100.0)), 1)
    return cs_score, z_accuracy_cp, z_top1_match, robotic_pacing


def _robust_scale(series: pd.Series, floor: float) -> tuple[float, float]:
    """compute median and consistency-adjusted MAD with a minimum noise floor."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return np.nan, floor
    med = float(clean.median())
    mad = float((clean - med).abs().median())
    sigma_hat = max(1.4826 * mad, floor)
    return med, sigma_hat


def _evaluate_self_baseline(
    games_df: pd.DataFrame,
    recent_window: int = DEFAULT_RECENT_WINDOW,
    min_history_games: int = MIN_HISTORY_GAMES,
    min_recent_games: int = MIN_RECENT_GAMES,
) -> dict:
    """compare recent game window against strictly prior games using Median/MAD + multi-signal gate."""
    total_games = len(games_df)
    min_total_required = min_history_games + min_recent_games

    if total_games < min_total_required:
        return {
            "temporal_status": "INSUFFICIENT_HISTORY",
            "historical_games": total_games,
            "recent_games": 0,
            "historical_cp_loss": np.nan,
            "recent_cp_loss": np.nan,
            "historical_top1_pct": np.nan,
            "recent_top1_pct": np.nan,
            "historical_critical_top1_pct": np.nan,
            "recent_critical_top1_pct": np.nan,
            "historical_avg_move_time": np.nan,
            "recent_avg_move_time": np.nan,
            "historical_time_cv": np.nan,
            "recent_time_cv": np.nan,
            "historical_robotic_pacing": np.nan,
            "recent_robotic_pacing": np.nan,
            "cp_loss_improvement": np.nan,
            "top1_improvement": np.nan,
            "critical_top1_improvement": np.nan,
            "time_cv_shift": np.nan,
            "temporal_anomaly_score": np.nan,
            "behavior_change_flag": False,
            "recent_cs_score": np.nan,
        }

    # Cap recent window at 1/3 of available games so historical baseline stays >= 2x recent window
    w_recent = min(recent_window, max(min_recent_games, total_games // 3))
    hist_df = games_df.iloc[: total_games - w_recent]
    rec_df = games_df.iloc[total_games - w_recent :]

    n_hist = len(hist_df)
    n_rec = len(rec_df)
    eff_n = np.sqrt(min(n_rec, 10))

    # Move-weighted averages per period for clean, interpretable reporting
    def _period_summary(sub: pd.DataFrame) -> dict:
        w = sub["game_moves"].clip(lower=1)
        avg_cp = float(np.average(sub["game_cp_loss"], weights=w))
        avg_capped_cp = float(np.average(sub["game_capped_cp_loss"], weights=w))
        top1 = float(np.average(sub["game_top1_pct"], weights=w))
        avg_t = float(np.average(sub["game_avg_move_time"], weights=w))
        exp_t_cv = float(np.average(sub["exp_time_cv"], weights=w))
        exp_t_cv_std = float(np.average(sub["exp_time_cv_std"], weights=w))

        crit_sub = sub.dropna(subset=["game_critical_top1_pct", "game_critical_moves"])
        if not crit_sub.empty and crit_sub["game_critical_moves"].sum() > 0:
            crit_top1 = float(np.average(crit_sub["game_critical_top1_pct"], weights=crit_sub["game_critical_moves"]))
        else:
            crit_top1 = np.nan

        cv_sub = sub.dropna(subset=["game_time_cv"])
        if not cv_sub.empty:
            t_cv = float(np.average(cv_sub["game_time_cv"], weights=cv_sub["game_moves"].clip(lower=1)))
            rob = round(float(np.clip(((exp_t_cv - t_cv) / max(exp_t_cv_std, 0.15)) * 3.0, 0.0, 10.0)), 2)
        else:
            t_cv = np.nan
            rob = 0.0

        return {
            "avg_cp_loss": round(avg_cp, 2),
            "avg_capped_cp_loss": round(avg_capped_cp, 2),
            "top1_pct": round(top1, 2),
            "critical_top1_pct": round(crit_top1, 2) if not np.isnan(crit_top1) else np.nan,
            "avg_move_time": round(avg_t, 2),
            "time_cv": round(t_cv, 3) if not np.isnan(t_cv) else np.nan,
            "robotic_pacing": rob,
            "moves_analyzed": int(sub["game_moves"].sum()),
            "exp_cp_loss": float(np.average(sub["exp_cp_loss"], weights=w)),
            "exp_cp_loss_std": float(np.average(sub["exp_cp_loss_std"], weights=w)),
            "exp_capped_cp_loss": float(np.average(sub["exp_capped_cp_loss"], weights=w)),
            "exp_capped_cp_loss_std": float(np.average(sub["exp_capped_cp_loss_std"], weights=w)),
            "exp_top1": float(np.average(sub["exp_top1"], weights=w)),
            "exp_top1_std": float(np.average(sub["exp_top1_std"], weights=w)),
            "exp_time_cv": exp_t_cv,
            "exp_time_cv_std": exp_t_cv_std,
        }

    h_sum = _period_summary(hist_df)
    r_sum = _period_summary(rec_df)

    # Game-level Median & MAD on strictly prior games
    med_cp, sig_cp = _robust_scale(hist_df["game_cp_loss"], floor=4.0)
    med_top1, sig_top1 = _robust_scale(hist_df["game_top1_pct"], floor=4.0)
    med_crit, sig_crit = _robust_scale(hist_df["game_critical_top1_pct"], floor=5.0)
    med_time, sig_time = _robust_scale(hist_df["game_avg_move_time"], floor=0.8)
    med_cv, sig_cv = _robust_scale(hist_df["game_time_cv"], floor=0.08)

    z_cp = (med_cp - r_sum["avg_cp_loss"]) / (sig_cp / eff_n)
    z_top1 = (r_sum["top1_pct"] - med_top1) / (sig_top1 / eff_n)

    if (
        not np.isnan(med_crit)
        and not np.isnan(r_sum["critical_top1_pct"])
        and hist_df["game_critical_top1_pct"].notna().sum() >= 4
        and rec_df["game_critical_top1_pct"].notna().sum() >= 2
    ):
        z_crit = (r_sum["critical_top1_pct"] - med_crit) / (sig_crit / eff_n)
    else:
        z_crit = 0.0

    if not np.isnan(med_cv) and not np.isnan(r_sum["time_cv"]):
        z_cv = (med_cv - r_sum["time_cv"]) / (sig_cv / eff_n)
    else:
        z_cv = 0.0

    z_time = abs(r_sum["avg_move_time"] - med_time) / (sig_time / eff_n)

    # Independent behavioral pillars (threshold Z >= 2.0)
    precision_pillar_z = max(z_cp, z_top1)
    critical_pillar_z = z_crit
    clock_pillar_z = max(z_cv, 0.7 * z_time)

    active_pillars = int(precision_pillar_z >= 2.0) + int(critical_pillar_z >= 2.0) + int(clock_pillar_z >= 2.0)
    if active_pillars <= 1:
        concordance_mult = 0.35
    elif active_pillars == 2:
        concordance_mult = 0.80
    else:
        concordance_mult = 1.00

    # Sample-size reliability shrinkage
    sample_weight = min(1.0, n_hist / 25.0) * min(1.0, n_rec / 10.0)

    # Deadband of 1.0 sigma filters out ordinary day-to-day improvement
    raw_temporal = (
        12.0 * max(0.0, z_cp - 1.0)
        + 12.0 * max(0.0, z_top1 - 1.0)
        + 10.0 * max(0.0, z_crit - 1.0)
        + 14.0 * max(0.0, z_cv - 1.0)
        + 6.0 * max(0.0, z_time - 1.2)
    )
    temporal_score = round(float(np.clip(raw_temporal * concordance_mult * sample_weight, 0.0, 100.0)), 1)

    cp_imp = round(h_sum["avg_cp_loss"] - r_sum["avg_cp_loss"], 2)
    top1_imp = round(r_sum["top1_pct"] - h_sum["top1_pct"], 2)
    crit_imp = (
        round(r_sum["critical_top1_pct"] - h_sum["critical_top1_pct"], 2)
        if not np.isnan(r_sum["critical_top1_pct"]) and not np.isnan(h_sum["critical_top1_pct"])
        else np.nan
    )
    cv_shift = (
        round(h_sum["time_cv"] - r_sum["time_cv"], 3)
        if not np.isnan(h_sum["time_cv"]) and not np.isnan(r_sum["time_cv"])
        else np.nan
    )

    practical_accuracy_jump = (cp_imp >= 8.0) or (top1_imp >= 6.0)
    behavior_change_flag = bool(
        temporal_score >= 55.0
        and active_pillars >= 2
        and precision_pillar_z >= 2.0
        and practical_accuracy_jump
    )

    rec_peak3 = _compute_peak3_metrics(
        rec_df,
        fallback_capped_cp=r_sum["avg_capped_cp_loss"],
        fallback_top1_pct=r_sum["top1_pct"],
        fallback_moves=r_sum["moves_analyzed"],
    )
    recent_cs_score, _, _, _ = _compute_cs_score(
        avg_capped_cp_loss=r_sum["avg_capped_cp_loss"],
        top1_pct=r_sum["top1_pct"],
        critical_top1_pct=r_sum["critical_top1_pct"],
        time_cv=r_sum["time_cv"],
        moves_analyzed=r_sum["moves_analyzed"],
        exp_capped_cp_loss=r_sum["exp_capped_cp_loss"],
        exp_capped_cp_loss_std=r_sum["exp_capped_cp_loss_std"],
        exp_top1=r_sum["exp_top1"],
        exp_top1_std=r_sum["exp_top1_std"],
        exp_time_cv=r_sum["exp_time_cv"],
        exp_time_cv_std=r_sum["exp_time_cv_std"],
        peak3_cp_loss=rec_peak3["peak3_cp_loss"],
        peak3_top1_pct=rec_peak3["peak3_top1_pct"],
        peak3_games=rec_peak3["peak3_games"],
        eligible_games=rec_peak3["eligible_games"],
        peak3_moves=rec_peak3["peak3_moves"],
    )

    return {
        "temporal_status": "SUFFICIENT_HISTORY",
        "historical_games": n_hist,
        "recent_games": n_rec,
        "historical_cp_loss": h_sum["avg_cp_loss"],
        "recent_cp_loss": r_sum["avg_cp_loss"],
        "historical_top1_pct": h_sum["top1_pct"],
        "recent_top1_pct": r_sum["top1_pct"],
        "historical_critical_top1_pct": h_sum["critical_top1_pct"],
        "recent_critical_top1_pct": r_sum["critical_top1_pct"],
        "historical_avg_move_time": h_sum["avg_move_time"],
        "recent_avg_move_time": r_sum["avg_move_time"],
        "historical_time_cv": h_sum["time_cv"],
        "recent_time_cv": r_sum["time_cv"],
        "historical_robotic_pacing": h_sum["robotic_pacing"],
        "recent_robotic_pacing": r_sum["robotic_pacing"],
        "cp_loss_improvement": cp_imp,
        "top1_improvement": top1_imp,
        "critical_top1_improvement": crit_imp,
        "time_cv_shift": cv_shift,
        "temporal_anomaly_score": temporal_score,
        "behavior_change_flag": behavior_change_flag,
        "recent_cs_score": recent_cs_score,
    }


def score_custom_moves(
    moves_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    recent_window: int = DEFAULT_RECENT_WINDOW,
    min_history_games: int = MIN_HISTORY_GAMES,
) -> pd.DataFrame:
    con = duckdb.connect(database=":memory:")
    con.register("moves_df", moves_df)
    con.register("baseline_ref", baseline_df)

    # Single DuckDB pass: enrich against baseline_stats.json and summarize per game in chronological order
    game_level_query = f"""
    WITH enriched AS (
        SELECT
            m.*,
            LEAST(cp_loss, {CP_LOSS_CAP}) AS capped_cp_loss,
            CASE
                WHEN TRY_CAST(SPLIT_PART(CAST(time_control AS VARCHAR), '+', 1) AS INTEGER) < 480 THEN 'blitz'
                ELSE 'rapid'
            END AS speed,
            CASE
                WHEN TRY_CAST(player_elo AS INTEGER) IS NULL THEN 'global'
                WHEN TRY_CAST(player_elo AS INTEGER) < 1600 THEN 'under_1600'
                WHEN TRY_CAST(player_elo AS INTEGER) < 1900 THEN '1600_1899'
                WHEN TRY_CAST(player_elo AS INTEGER) < 2200 THEN '1900_2199'
                ELSE '2200_plus'
            END AS elo_bracket
        FROM moves_df m
    ),
    joined AS (
        SELECT
            e.*,
            COALESCE(r_exact.ref_cp_loss_mean, r_glob.ref_cp_loss_mean) AS ref_cp_loss_mean,
            COALESCE(r_exact.ref_cp_loss_std, r_glob.ref_cp_loss_std)   AS ref_cp_loss_std,
            COALESCE(r_exact.ref_capped_cp_loss_mean, r_glob.ref_capped_cp_loss_mean) AS ref_capped_cp_loss_mean,
            COALESCE(r_exact.ref_capped_cp_loss_std, r_glob.ref_capped_cp_loss_std)   AS ref_capped_cp_loss_std,
            COALESCE(r_exact.ref_top1_mean, r_glob.ref_top1_mean)       AS ref_top1_mean,
            COALESCE(r_exact.ref_top1_std, r_glob.ref_top1_std)         AS ref_top1_std,
            COALESCE(r_exact.ref_time_cv_mean, r_glob.ref_time_cv_mean) AS ref_time_cv_mean,
            COALESCE(r_exact.ref_time_cv_std, r_glob.ref_time_cv_std)   AS ref_time_cv_std
        FROM enriched e
        LEFT JOIN baseline_ref r_exact
            ON e.speed = r_exact.speed AND e.elo_bracket = r_exact.elo_bracket
        LEFT JOIN baseline_ref r_glob
            ON e.speed = r_glob.speed AND r_glob.elo_bracket = 'global'
    )
    SELECT
        player,
        speed,
        game_id,
        MIN(api_order) AS api_order,
        MIN(date) AS date,
        MAX(TRY_CAST(player_elo AS INTEGER)) AS game_elo,
        COUNT(*) AS game_moves,
        AVG(cp_loss) AS game_cp_loss,
        AVG(capped_cp_loss) AS game_capped_cp_loss,
        AVG(top1_match) * 100.0 AS game_top1_pct,
        COUNT(CASE WHEN ABS(best_cp) <= 150 AND move_number > 12 THEN 1 END) AS game_critical_moves,
        AVG(CASE WHEN ABS(best_cp) <= 150 AND move_number > 12 THEN top1_match END) * 100.0 AS game_critical_top1_pct,
        AVG(move_time) AS game_avg_move_time,
        STDDEV_SAMP(move_time) / NULLIF(AVG(move_time), 0) AS game_time_cv,
        AVG(ref_cp_loss_mean) AS exp_cp_loss,
        AVG(ref_cp_loss_std) AS exp_cp_loss_std,
        AVG(ref_capped_cp_loss_mean) AS exp_capped_cp_loss,
        AVG(ref_capped_cp_loss_std) AS exp_capped_cp_loss_std,
        AVG(ref_top1_mean) AS exp_top1,
        AVG(ref_top1_std) AS exp_top1_std,
        AVG(ref_time_cv_mean) AS exp_time_cv,
        AVG(ref_time_cv_std) AS exp_time_cv_std
    FROM joined
    GROUP BY player, speed, game_id
    ORDER BY player, speed, api_order DESC;
    """
    games_all_df = con.execute(game_level_query).df()

    overall_query = f"""
    WITH enriched AS (
        SELECT
            m.*,
            LEAST(cp_loss, {CP_LOSS_CAP}) AS capped_cp_loss,
            CASE
                WHEN TRY_CAST(SPLIT_PART(CAST(time_control AS VARCHAR), '+', 1) AS INTEGER) < 480 THEN 'blitz'
                ELSE 'rapid'
            END AS speed,
            CASE
                WHEN TRY_CAST(player_elo AS INTEGER) IS NULL THEN 'global'
                WHEN TRY_CAST(player_elo AS INTEGER) < 1600 THEN 'under_1600'
                WHEN TRY_CAST(player_elo AS INTEGER) < 1900 THEN '1600_1899'
                WHEN TRY_CAST(player_elo AS INTEGER) < 2200 THEN '1900_2199'
                ELSE '2200_plus'
            END AS elo_bracket
        FROM moves_df m
    ),
    joined AS (
        SELECT
            e.*,
            COALESCE(r_exact.ref_cp_loss_mean, r_glob.ref_cp_loss_mean) AS ref_cp_loss_mean,
            COALESCE(r_exact.ref_cp_loss_std, r_glob.ref_cp_loss_std)   AS ref_cp_loss_std,
            COALESCE(r_exact.ref_capped_cp_loss_mean, r_glob.ref_capped_cp_loss_mean) AS ref_capped_cp_loss_mean,
            COALESCE(r_exact.ref_capped_cp_loss_std, r_glob.ref_capped_cp_loss_std)   AS ref_capped_cp_loss_std,
            COALESCE(r_exact.ref_top1_mean, r_glob.ref_top1_mean)       AS ref_top1_mean,
            COALESCE(r_exact.ref_top1_std, r_glob.ref_top1_std)         AS ref_top1_std,
            COALESCE(r_exact.ref_time_cv_mean, r_glob.ref_time_cv_mean) AS ref_time_cv_mean,
            COALESCE(r_exact.ref_time_cv_std, r_glob.ref_time_cv_std)   AS ref_time_cv_std
        FROM enriched e
        LEFT JOIN baseline_ref r_exact
            ON e.speed = r_exact.speed AND e.elo_bracket = r_exact.elo_bracket
        LEFT JOIN baseline_ref r_glob
            ON e.speed = r_glob.speed AND r_glob.elo_bracket = 'global'
    )
    SELECT
        player,
        speed,
        MAX(TRY_CAST(player_elo AS INTEGER)) AS max_elo,
        COUNT(DISTINCT game_id) AS games_analyzed,
        COUNT(*) AS moves_analyzed,
        ROUND(AVG(cp_loss), 2) AS avg_cp_loss,
        ROUND(AVG(capped_cp_loss), 2) AS avg_capped_cp_loss,
        ROUND(AVG(ref_cp_loss_mean), 2) AS baseline_cp_loss,
        ROUND(AVG(top1_match) * 100, 2) AS top1_pct,
        ROUND(AVG(ref_top1_mean) * 100, 2) AS baseline_top1_pct,
        ROUND(AVG(CASE WHEN ABS(best_cp) <= 150 AND move_number > 12 THEN top1_match END) * 100, 2) AS critical_top1_pct,
        ROUND(AVG(move_time), 2) AS avg_move_time,
        ROUND(STDDEV_SAMP(move_time) / NULLIF(AVG(move_time), 0), 3) AS time_cv,
        AVG(ref_cp_loss_mean) AS exp_cp_loss,
        AVG(ref_cp_loss_std) AS exp_cp_loss_std,
        AVG(ref_capped_cp_loss_mean) AS exp_capped_cp_loss,
        AVG(ref_capped_cp_loss_std) AS exp_capped_cp_loss_std,
        AVG(ref_top1_mean) AS exp_top1,
        AVG(ref_top1_std) AS exp_top1_std,
        AVG(ref_time_cv_mean) AS exp_time_cv,
        AVG(ref_time_cv_std) AS exp_time_cv_std
    FROM joined
    GROUP BY player, speed
    HAVING COUNT(*) >= {MIN_EVALUATED_MOVES};
    """
    overall_df = con.execute(overall_query).df()
    con.close()

    output_rows = []
    for row in overall_df.itertuples():
        # Strictly ordered oldest -> newest for this (player, speed)
        sub_games = (
            games_all_df[(games_all_df["player"] == row.player) & (games_all_df["speed"] == row.speed)]
            .sort_values(by="api_order", ascending=False)
            .reset_index(drop=True)
        )
        overall_peak3 = _compute_peak3_metrics(
            sub_games,
            fallback_capped_cp=float(row.avg_capped_cp_loss),
            fallback_top1_pct=float(row.top1_pct),
            fallback_moves=int(row.moves_analyzed),
        )

        cs_score, z_acc, z_top1, rob_pacing = _compute_cs_score(
            avg_capped_cp_loss=float(row.avg_capped_cp_loss),
            top1_pct=float(row.top1_pct),
            critical_top1_pct=None if pd.isna(row.critical_top1_pct) else float(row.critical_top1_pct),
            time_cv=None if pd.isna(row.time_cv) else float(row.time_cv),
            moves_analyzed=int(row.moves_analyzed),
            exp_capped_cp_loss=float(row.exp_capped_cp_loss),
            exp_capped_cp_loss_std=float(row.exp_capped_cp_loss_std),
            exp_top1=float(row.exp_top1),
            exp_top1_std=float(row.exp_top1_std),
            exp_time_cv=float(row.exp_time_cv),
            exp_time_cv_std=float(row.exp_time_cv_std),
            peak3_cp_loss=overall_peak3["peak3_cp_loss"],
            peak3_top1_pct=overall_peak3["peak3_top1_pct"],
            peak3_games=overall_peak3["peak3_games"],
            eligible_games=overall_peak3["eligible_games"],
            peak3_moves=overall_peak3["peak3_moves"],
        )

        temp_metrics = _evaluate_self_baseline(
            sub_games,
            recent_window=recent_window,
            min_history_games=min_history_games,
            min_recent_games=MIN_RECENT_GAMES,
        )

        # Integrate cross-sectional and temporal dimensions without penalizing stable or small-sample players
        if temp_metrics["temporal_status"] == "SUFFICIENT_HISTORY":
            t_score = float(temp_metrics["temporal_anomaly_score"])
            rec_cs = float(temp_metrics["recent_cs_score"])
            if t_score >= 35.0:
                effective_cs = (0.40 * cs_score) + (0.60 * rec_cs)
            else:
                effective_cs = cs_score

            if temp_metrics["behavior_change_flag"]:
                temporal_boost = 0.30 * t_score
            elif t_score > 35.0:
                temporal_boost = 0.12 * (t_score - 35.0)
            else:
                temporal_boost = 0.0

            final_score = round(float(np.clip(effective_cs + temporal_boost, 0.0, 100.0)), 1)
        else:
            final_score = cs_score

        if final_score >= 75.0:
            risk_tier = "HIGH_RISK"
        elif final_score >= 45.0:
            risk_tier = "MODERATE_SUSPICION"
        else:
            risk_tier = "NORMAL"

        output_rows.append({
            "player": row.player,
            "speed": row.speed,
            "max_elo": None if pd.isna(row.max_elo) else int(row.max_elo),
            "games_analyzed": int(row.games_analyzed),
            "moves_analyzed": int(row.moves_analyzed),
            "avg_cp_loss": row.avg_cp_loss,
            "baseline_cp_loss": row.baseline_cp_loss,
            "peak3_cp_loss": round(overall_peak3["peak3_cp_loss"], 2),
            "top1_pct": row.top1_pct,
            "baseline_top1_pct": row.baseline_top1_pct,
            "peak3_top1_pct": round(overall_peak3["peak3_top1_pct"], 2),
            "critical_top1_pct": row.critical_top1_pct,
            "avg_move_time": row.avg_move_time,
            "time_cv": row.time_cv,
            "z_accuracy_cp": z_acc,
            "z_top1_match": z_top1,
            "robotic_pacing_score": rob_pacing,
            "temporal_status": temp_metrics["temporal_status"],
            "historical_games": temp_metrics["historical_games"],
            "recent_games": temp_metrics["recent_games"],
            "historical_cp_loss": temp_metrics["historical_cp_loss"],
            "recent_cp_loss": temp_metrics["recent_cp_loss"],
            "historical_top1_pct": temp_metrics["historical_top1_pct"],
            "recent_top1_pct": temp_metrics["recent_top1_pct"],
            "historical_critical_top1_pct": temp_metrics["historical_critical_top1_pct"],
            "recent_critical_top1_pct": temp_metrics["recent_critical_top1_pct"],
            "historical_avg_move_time": temp_metrics["historical_avg_move_time"],
            "recent_avg_move_time": temp_metrics["recent_avg_move_time"],
            "historical_time_cv": temp_metrics["historical_time_cv"],
            "recent_time_cv": temp_metrics["recent_time_cv"],
            "historical_robotic_pacing": temp_metrics["historical_robotic_pacing"],
            "recent_robotic_pacing": temp_metrics["recent_robotic_pacing"],
            "cp_loss_improvement": temp_metrics["cp_loss_improvement"],
            "top1_improvement": temp_metrics["top1_improvement"],
            "critical_top1_improvement": temp_metrics["critical_top1_improvement"],
            "time_cv_shift": temp_metrics["time_cv_shift"],
            "temporal_anomaly_score": temp_metrics["temporal_anomaly_score"],
            "behavior_change_flag": temp_metrics["behavior_change_flag"],
            "cross_sectional_score": cs_score,
            "fraud_risk_score": final_score,
            "risk_tier": risk_tier,
        })

    result_df = pd.DataFrame(output_rows)
    if not result_df.empty:
        result_df = result_df.sort_values(by="fraud_risk_score", ascending=False).reset_index(drop=True)
    return result_df


def main():
    parser = argparse.ArgumentParser(description="Analyze a specific Lichess player over N recent games.")
    parser.add_argument("--user", required=True, help="Lichess username")
    parser.add_argument("--games", type=int, default=60, help="Number of recent Blitz/Rapid games to download")
    parser.add_argument("--recent-games", type=int, default=DEFAULT_RECENT_WINDOW, help="Target recent window size per speed")
    parser.add_argument("--min-history", type=int, default=MIN_HISTORY_GAMES, help="Minimum prior games per speed for self-baseline")
    args = parser.parse_args()

    print(f"[*] Downloading up to {args.games} Blitz/Rapid games for '{args.user}'...")
    pgn_text = fetch_player_pgn(args.user, args.games)
    if not pgn_text.strip():
        print(f"[!] No games returned for '{args.user}'. Check the username or try again.")
        return

    engine_path = resolve_stockfish_path()
    engine = chess.engine.SimpleEngine.popen_uci(engine_path)
    engine.configure({"Threads": 4, "Hash": 256})
    try:
        rows = extract_player_moves(pgn_text, args.user, args.games, engine)
    finally:
        engine.quit()

    if not rows:
        print(f"[!] No clock-tagged moves after ply 10 found for '{args.user}'.")
        return

    moves_df = pd.DataFrame(rows)
    baseline_df = load_baseline_df(BASELINE_JSON)
    result_df = score_custom_moves(
        moves_df,
        baseline_df,
        recent_window=args.recent_games,
        min_history_games=args.min_history,
    )
    if result_df.empty:
        print(f"[!] No speed pool reached the minimum of {MIN_EVALUATED_MOVES} evaluated moves for '{args.user}'.")
        return

    # append/update separate log without touching the main pipeline outputs
    if os.path.exists(OUT_CUSTOM_CSV):
        prev = pd.read_csv(OUT_CUSTOM_CSV)
        combined = pd.concat([prev, result_df], ignore_index=True)
    else:
        combined = result_df
    combined.to_csv(OUT_CUSTOM_CSV, index=False)

    print(f"\n[OK] Evaluated {len(moves_df)} moves for '{args.user}':\n")
    display_cols = [
        "player", "speed", "max_elo", "temporal_status", "historical_games", "recent_games",
        "historical_cp_loss", "recent_cp_loss", "cp_loss_improvement",
        "historical_top1_pct", "recent_top1_pct", "top1_improvement",
        "historical_time_cv", "recent_time_cv", "temporal_anomaly_score",
        "behavior_change_flag", "cross_sectional_score", "fraud_risk_score", "risk_tier",
    ]
    print(result_df[display_cols].to_string(index=False))
    print(f"\n[*] Saved result log to {OUT_CUSTOM_CSV}")


if __name__ == "__main__":
    main()