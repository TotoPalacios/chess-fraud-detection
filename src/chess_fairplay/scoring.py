import inspect
import json
import math
import warnings
from datetime import datetime, timezone
from pathlib import Path
import joblib
import duckdb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from chess_fairplay.config import (
    BASELINE_JSON,
    BLUNDER_WP_LOSS_THRESHOLD,
    CLASSIFIER_EVAL_JSON,
    CLASSIFIER_MODEL_PATH,
    CP_LOSS_CAP,
    CUSTOM_CHECK_CSV,
    FAST_RECAPTURE_SEC,
    HIGH_RISK_THRESHOLD,
    MAX_EFF_MOVES,
    MAX_PEAK3_MOVES,
    MIN_CRITICAL_MOVES,
    MIN_EVALUATED_MOVES,
    MIN_PACING_MOVES,
    MODERATE_SUSPICION_THRESHOLD,
    WP_LOSS_CAP,
)
from chess_fairplay.engine import cp_to_win_prob

MIN_HISTORY_GAMES = 12
MIN_RECENT_GAMES = 6
DEFAULT_RECENT_WINDOW = 10


# ==============================================================================
# BASELINE LOADING & SHARED STATISTICAL PRIMITIVES
# ==============================================================================

def compute_order_bias(eligible_games: int, peak3_games: int) -> float:
    """Order-statistic adjustment for selecting the best k games out of N eligible games."""
    if eligible_games > peak3_games and peak3_games > 0:
        return float(
            math.sqrt(peak3_games)
            * 1.05
            * math.sqrt(math.log(eligible_games / peak3_games))
            - ((eligible_games - peak3_games) / (eligible_games - peak3_games + 0.5))
        )
    return 0.0


def classify_risk_tier(score: float) -> str:
    """Assign unified risk tier across both batch and individual tools."""
    if score >= HIGH_RISK_THRESHOLD:
        return "HIGH_RISK"
    if score >= MODERATE_SUSPICION_THRESHOLD:
        return "MODERATE_SUSPICION"
    return "NORMAL"


def validate_multipv_baseline_compat(
    requested_multipv: int,
    baseline_json_path: str | Path = BASELINE_JSON,
) -> None:
    """Gate MultiPV=3 features so MultiPV=3 evals can never be compared against MultiPV=2 baselines."""
    req = int(requested_multipv)
    if req <= 2:
        return
    path = Path(baseline_json_path)
    if not path.is_file():
        raise ValueError(
            f"MultiPV={req} requires a matching MultiPV={req} baseline at {path}. "
            f"Rebuild baseline first: python src/00_build_baseline.py --force --multipv {req}"
        )
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    base_mpv = int(payload.get("multipv", 2))
    if base_mpv != req:
        raise ValueError(
            f"MultiPV mismatch: requested MultiPV={req}, but {path} was calibrated with MultiPV={base_mpv}. "
            f"MultiPV={req} evals cannot be compared against MultiPV={base_mpv} baselines. "
            f"Rebuild first with: python src/00_build_baseline.py --force --multipv {req}"
        )


def load_baseline_df(json_path: str | Path = BASELINE_JSON) -> pd.DataFrame:
    """Flatten baseline_stats.json into a tabular DataFrame for DuckDB/Python joins."""
    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(f"Baseline file not found at {path}. Run src/00_build_baseline.py first.")

    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    control_benchmarks = payload.get("benchmarks", {}).get("control_0", {})
    rows = []
    for speed, brackets in control_benchmarks.items():
        for bracket, metrics in brackets.items():
            capped_cp_mean = metrics.get("capped_cp_loss_mean", metrics["cp_loss_mean"])
            capped_cp_std = metrics.get("capped_cp_loss_std", metrics["cp_loss_std"])
            wp_mean = metrics.get("wp_loss_mean", max(1.0, capped_cp_mean * 0.14))
            wp_std = metrics.get("wp_loss_std", max(2.0, capped_cp_std * 0.14))
            capped_wp_mean = metrics.get("capped_wp_loss_mean", wp_mean)
            capped_wp_std = metrics.get("capped_wp_loss_std", wp_std)

            top1_mean = metrics["top1_mean"]
            top1_std = max(metrics["top1_std"], 0.05)
            crit_top1_mean = metrics.get("critical_top1_mean", top1_mean)
            crit_top1_std = max(metrics.get("critical_top1_std", top1_std), 0.05)
            blunder_mean = metrics.get("blunder_rate_mean", 0.12)
            # Binomial per-move std sqrt(0.12 * 0.88) ~= 0.325 for legacy JSONs lacking blunder_rate_std
            blunder_std = max(metrics.get("blunder_rate_std", 0.325), 0.05)

            cv_mean = metrics.get("winsor_time_cv_mean", metrics.get("time_cv_mean", 1.05))
            cv_std = max(metrics.get("winsor_time_cv_std", metrics.get("time_cv_std", 0.25)), 0.12)
            iqr_mean = metrics.get("time_iqr_ratio_mean", 1.10)
            iqr_std = max(metrics.get("time_iqr_ratio_std", 0.35), 0.15)
            recap_mean = metrics.get("fast_recapture_mean", 0.65)
            recap_std = max(metrics.get("fast_recapture_std", 0.20), 0.10)
            corr_mean = metrics.get("complexity_time_corr_mean", 0.15)
            corr_std = max(metrics.get("complexity_time_corr_std", 0.15), 0.10)

            rows.append({
                "speed": speed,
                "elo_bracket": bracket,
                "ref_cp_loss_mean": float(metrics["cp_loss_mean"]),
                "ref_cp_loss_std": max(float(metrics["cp_loss_std"]), 1.0),
                "ref_capped_cp_loss_mean": float(capped_cp_mean),
                "ref_capped_cp_loss_std": max(float(capped_cp_std), 1.0),
                "ref_wp_loss_mean": float(wp_mean),
                "ref_wp_loss_std": max(float(wp_std), 0.5),
                "ref_capped_wp_loss_mean": float(capped_wp_mean),
                "ref_capped_wp_loss_std": max(float(capped_wp_std), 0.5),
                "ref_top1_mean": float(top1_mean),
                "ref_top1_std": float(top1_std),
                "ref_critical_top1_mean": float(crit_top1_mean),
                "ref_critical_top1_std": float(crit_top1_std),
                "ref_blunder_rate_mean": float(blunder_mean),
                "ref_blunder_rate_std": float(blunder_std),
                "ref_time_mean": float(metrics["move_time_mean"]),
                "ref_time_std": max(float(metrics["move_time_std"]), 0.5),
                "ref_time_cv_mean": float(cv_mean),
                "ref_time_cv_std": float(cv_std),
                "ref_time_iqr_mean": float(iqr_mean),
                "ref_time_iqr_std": float(iqr_std),
                "ref_fast_recapture_mean": float(recap_mean),
                "ref_fast_recapture_std": float(recap_std),
                "ref_complexity_corr_mean": float(corr_mean),
                "ref_complexity_corr_std": float(corr_std),
            })

    return pd.DataFrame(rows)


# ==============================================================================
# ROBUST PACING & COMPLEXITY-TIME METRICS
# ==============================================================================

def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman rank correlation without requiring scipy."""
    if len(x) < MIN_PACING_MOVES:
        return np.nan
    rx = pd.Series(x).rank(method="average").to_numpy(dtype=float)
    ry = pd.Series(y).rank(method="average").to_numpy(dtype=float)
    sx = float(np.std(rx))
    sy = float(np.std(ry))
    if sx == 0.0 or sy == 0.0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def compute_robust_pacing_metrics(sub: pd.DataFrame) -> dict:
    """Compute winsorized time CV, IQR dispersion, fast-recapture rate, and complexity-time correlation.

    Excludes time scrambles (clock_seconds < 30s) whenever at least MIN_PACING_MOVES non-scramble
    moves exist so end-of-game flag rushes do not distort pacing behavior.
    """
    if sub.empty or "move_time" not in sub.columns:
        return {
            "avg_move_time": np.nan,
            "raw_time_cv": np.nan,
            "winsorized_time_cv": np.nan,
            "time_iqr_ratio": np.nan,
            "fast_recapture_rate": np.nan,
            "complexity_time_corr": np.nan,
        }

    valid = sub.dropna(subset=["move_time"])
    if valid.empty:
        return {
            "avg_move_time": np.nan,
            "raw_time_cv": np.nan,
            "winsorized_time_cv": np.nan,
            "time_iqr_ratio": np.nan,
            "fast_recapture_rate": np.nan,
            "complexity_time_corr": np.nan,
        }

    # Filter out time scrambles (< 30s remaining) when enough normal-clock moves exist
    if "is_time_scramble" in valid.columns:
        non_scramble = valid[valid["is_time_scramble"] == 0]
    elif "clock_seconds" in valid.columns:
        non_scramble = valid[valid["clock_seconds"] >= 30.0]
    else:
        non_scramble = valid

    pacing = non_scramble if len(non_scramble) >= MIN_PACING_MOVES else valid
    times = pacing["move_time"].to_numpy(dtype=float)

    avg_t = float(np.mean(times))
    raw_cv = float(np.std(times, ddof=1) / avg_t) if len(times) >= 2 and avg_t > 0 else np.nan

    # Winsorize at [5th, 95th] order statistics (discrete endpoints so a single 300s disconnect cannot pull P95 via interpolation)
    if len(times) >= MIN_PACING_MOVES:
        lo = float(np.percentile(times, 5.0, method="higher"))
        hi = float(np.percentile(times, 95.0, method="lower"))
        if hi < lo:
            lo, hi = hi, lo
        w_times = np.clip(times, lo, hi)
    else:
        w_times = times

    w_mean = float(np.mean(w_times))
    winsor_cv = float(np.std(w_times, ddof=1) / w_mean) if len(w_times) >= 2 and w_mean > 0 else np.nan

    q25, med, q75 = np.percentile(times, [25.0, 50.0, 75.0])
    iqr_ratio = float((q75 - q25) / max(med, 0.5))

    # Fast-recapture rate: share of obvious recaptures played in <= 2.0s (requires >= 3 recaptures)
    fast_recap = np.nan
    if "is_recapture" in pacing.columns:
        recaps = pacing[pacing["is_recapture"] == 1]["move_time"].dropna()
        if len(recaps) >= 3:
            fast_recap = float((recaps <= FAST_RECAPTURE_SEC).mean())

    # Complexity vs. move-time correlation: humans think longer in narrow-MultiPV positions
    comp_corr = np.nan
    if "multipv_gap_cp" in pacing.columns:
        comp_sub = pacing.dropna(subset=["multipv_gap_cp", "move_time"])
        if len(comp_sub) >= MIN_PACING_MOVES:
            gap = np.clip(comp_sub["multipv_gap_cp"].to_numpy(dtype=float), 0.0, 1000.0)
            complexity = 1.0 / (1.0 + (gap / 50.0))
            log_time = np.log1p(np.clip(comp_sub["move_time"].to_numpy(dtype=float), 0.0, 600.0))
            comp_corr = _spearman_corr(complexity, log_time)

    return {
        "avg_move_time": round(avg_t, 2),
        "raw_time_cv": round(raw_cv, 3) if not np.isnan(raw_cv) else np.nan,
        "winsorized_time_cv": round(winsor_cv, 3) if not np.isnan(winsor_cv) else np.nan,
        "time_iqr_ratio": round(iqr_ratio, 3) if not np.isnan(iqr_ratio) else np.nan,
        "fast_recapture_rate": round(fast_recap, 3) if not np.isnan(fast_recap) else np.nan,
        "complexity_time_corr": round(comp_corr, 3) if not np.isnan(comp_corr) else np.nan,
    }


def compute_robotic_pacing_score(
    winsor_cv: float | None,
    exp_time_cv: float,
    exp_time_cv_std: float,
    *,
    time_iqr_ratio: float | None = None,
    exp_time_iqr: float = 1.10,
    exp_time_iqr_std: float = 0.35,
    fast_recapture_rate: float | None = None,
    exp_fast_recapture: float = 0.65,
    exp_fast_recapture_std: float = 0.20,
    complexity_time_corr: float | None = None,
    exp_complexity_corr: float = 0.15,
    exp_complexity_corr_std: float = 0.15,
) -> float:
    """Compute robust 0-10 pacing anomaly score combining dispersion, fast recaptures, and complexity response."""
    components = []

    if winsor_cv is not None and not np.isnan(winsor_cv):
        z_cv = (exp_time_cv - float(winsor_cv)) / max(float(exp_time_cv_std), 0.12)
        components.append((0.45, max(0.0, z_cv)))

    if time_iqr_ratio is not None and not np.isnan(time_iqr_ratio):
        z_iqr = (exp_time_iqr - float(time_iqr_ratio)) / max(float(exp_time_iqr_std), 0.15)
        components.append((0.25, max(0.0, z_iqr)))

    if fast_recapture_rate is not None and not np.isnan(fast_recapture_rate):
        # Engine relay users pause even on trivial recaptures (lower fast_recapture_rate than peers)
        z_recap = (exp_fast_recapture - float(fast_recapture_rate)) / max(float(exp_fast_recapture_std), 0.10)
        components.append((0.15, max(0.0, z_recap)))

    if complexity_time_corr is not None and not np.isnan(complexity_time_corr):
        # Engine relay users show flat/zero correlation between position complexity and move time
        z_corr = (exp_complexity_corr - float(complexity_time_corr)) / max(float(exp_complexity_corr_std), 0.10)
        components.append((0.15, max(0.0, z_corr)))

    if not components:
        return 0.0

    total_w = sum(w for w, _ in components)
    weighted_z = sum(w * z for w, z in components) / total_w
    return round(float(np.clip(weighted_z * 3.0, 0.0, 10.0)), 2)


# ==============================================================================
# SINGLE-SOURCE-OF-TRUTH CROSS-SECTIONAL SCORING
# ==============================================================================

def _normalize_moves_dataframe(moves_df: pd.DataFrame) -> pd.DataFrame:
    """Ensure required columns exist (supporting both upgraded MultiPV/WP and legacy inputs)."""
    df = moves_df.copy()

    if "cohort" not in df.columns:
        df["cohort"] = df["group"] if "group" in df.columns else "custom_check"
    if "api_order" not in df.columns:
        df["api_order"] = 0
    if "is_scorable" not in df.columns:
        df["is_scorable"] = 1
    if "is_critical" not in df.columns:
        if "best_cp" in df.columns and "move_number" in df.columns:
            df["is_critical"] = (
                (df["is_scorable"] == 1)
                & (df["best_cp"].abs() <= 150)
                & (df["move_number"] > 12)
            ).astype(int)
        else:
            df["is_critical"] = 0
    if "is_recapture" not in df.columns:
        df["is_recapture"] = 0
    if "is_time_scramble" not in df.columns:
        if "clock_seconds" in df.columns:
            df["is_time_scramble"] = (df["clock_seconds"] < 30.0).astype(int)
        else:
            df["is_time_scramble"] = 0
    if "multipv_gap_cp" not in df.columns:
        df["multipv_gap_cp"] = np.nan

    if "wp_loss" not in df.columns:
        # Derive Win Probability Loss from best_cp and cp_loss for legacy datasets
        def _row_wp(r):
            if pd.isna(r["cp_loss"]) or pd.isna(r["best_cp"]):
                return np.nan
            played = float(r["best_cp"]) - float(r["cp_loss"])
            return round(max(0.0, cp_to_win_prob(float(r["best_cp"])) - cp_to_win_prob(played)), 3)

        df["wp_loss"] = df.apply(_row_wp, axis=1)

    return df


def enrich_moves_with_baseline(
    moves_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
) -> pd.DataFrame:
    """Enrich move-level DataFrame with expanded 6-tier Elo brackets and baseline reference stats via DuckDB."""
    norm_df = _normalize_moves_dataframe(moves_df)
    con = duckdb.connect(database=":memory:")
    con.register("moves_df", norm_df)
    con.register("baseline_ref", baseline_df)

    has_speed = "speed" in norm_df.columns
    if has_speed:
        base_select = "m.* EXCLUDE (speed)"
        speed_expr = "LOWER(CAST(m.speed AS VARCHAR))"
    else:
        base_select = "m.*"
        est_expr = (
            "(TRY_CAST(SPLIT_PART(CAST(m.time_control AS VARCHAR), '+', 1) AS DOUBLE) "
            "+ 40.0 * COALESCE(TRY_CAST(NULLIF(SPLIT_PART(CAST(m.time_control AS VARCHAR), '+', 2), '') AS DOUBLE), 0.0))"
        )
        speed_expr = (
            f"CASE WHEN {est_expr} < 180 THEN 'bullet' "
            f"WHEN {est_expr} < 480 THEN 'blitz' "
            f"WHEN {est_expr} < 1500 THEN 'rapid' "
            f"ELSE 'classical' END"
        )

    query = f"""
    WITH base AS (
        SELECT
            {base_select},
            CASE WHEN m.cp_loss IS NOT NULL THEN LEAST(CAST(m.cp_loss AS DOUBLE), {CP_LOSS_CAP}) ELSE NULL END AS capped_cp_loss,
            CASE WHEN m.wp_loss IS NOT NULL THEN LEAST(CAST(m.wp_loss AS DOUBLE), {WP_LOSS_CAP}) ELSE NULL END AS capped_wp_loss,
            {speed_expr} AS speed,
            CASE
                WHEN TRY_CAST(m.player_elo AS INTEGER) IS NULL THEN 'global'
                WHEN TRY_CAST(m.player_elo AS INTEGER) < 1200 THEN 'under_1200'
                WHEN TRY_CAST(m.player_elo AS INTEGER) < 1500 THEN '1200_1499'
                WHEN TRY_CAST(m.player_elo AS INTEGER) < 1800 THEN '1500_1799'
                WHEN TRY_CAST(m.player_elo AS INTEGER) < 2100 THEN '1800_2099'
                WHEN TRY_CAST(m.player_elo AS INTEGER) < 2400 THEN '2100_2399'
                ELSE '2400_plus'
            END AS elo_bracket
        FROM moves_df m
    )
    SELECT
        b.*,
        COALESCE(r_exact.ref_cp_loss_mean, r_glob.ref_cp_loss_mean) AS ref_cp_loss_mean,
        COALESCE(r_exact.ref_cp_loss_std, r_glob.ref_cp_loss_std) AS ref_cp_loss_std,
        COALESCE(r_exact.ref_capped_cp_loss_mean, r_glob.ref_capped_cp_loss_mean) AS ref_capped_cp_loss_mean,
        COALESCE(r_exact.ref_capped_cp_loss_std, r_glob.ref_capped_cp_loss_std) AS ref_capped_cp_loss_std,
        COALESCE(r_exact.ref_wp_loss_mean, r_glob.ref_wp_loss_mean) AS ref_wp_loss_mean,
        COALESCE(r_exact.ref_wp_loss_std, r_glob.ref_wp_loss_std) AS ref_wp_loss_std,
        COALESCE(r_exact.ref_capped_wp_loss_mean, r_glob.ref_capped_wp_loss_mean) AS ref_capped_wp_loss_mean,
        COALESCE(r_exact.ref_capped_wp_loss_std, r_glob.ref_capped_wp_loss_std) AS ref_capped_wp_loss_std,
        COALESCE(r_exact.ref_top1_mean, r_glob.ref_top1_mean) AS ref_top1_mean,
        COALESCE(r_exact.ref_top1_std, r_glob.ref_top1_std) AS ref_top1_std,
        COALESCE(r_exact.ref_critical_top1_mean, r_glob.ref_critical_top1_mean) AS ref_critical_top1_mean,
        COALESCE(r_exact.ref_critical_top1_std, r_glob.ref_critical_top1_std) AS ref_critical_top1_std,
        COALESCE(r_exact.ref_blunder_rate_mean, r_glob.ref_blunder_rate_mean) AS ref_blunder_rate_mean,
        COALESCE(r_exact.ref_blunder_rate_std, r_glob.ref_blunder_rate_std) AS ref_blunder_rate_std,
        COALESCE(r_exact.ref_time_mean, r_glob.ref_time_mean) AS ref_time_mean,
        COALESCE(r_exact.ref_time_std, r_glob.ref_time_std) AS ref_time_std,
        COALESCE(r_exact.ref_time_cv_mean, r_glob.ref_time_cv_mean) AS ref_time_cv_mean,
        COALESCE(r_exact.ref_time_cv_std, r_glob.ref_time_cv_std) AS ref_time_cv_std,
        COALESCE(r_exact.ref_time_iqr_mean, r_glob.ref_time_iqr_mean) AS ref_time_iqr_mean,
        COALESCE(r_exact.ref_time_iqr_std, r_glob.ref_time_iqr_std) AS ref_time_iqr_std,
        COALESCE(r_exact.ref_fast_recapture_mean, r_glob.ref_fast_recapture_mean) AS ref_fast_recapture_mean,
        COALESCE(r_exact.ref_fast_recapture_std, r_glob.ref_fast_recapture_std) AS ref_fast_recapture_std,
        COALESCE(r_exact.ref_complexity_corr_mean, r_glob.ref_complexity_corr_mean) AS ref_complexity_corr_mean,
        COALESCE(r_exact.ref_complexity_corr_std, r_glob.ref_complexity_corr_std) AS ref_complexity_corr_std
    FROM base b
    LEFT JOIN baseline_ref r_exact
        ON b.speed = r_exact.speed AND b.elo_bracket = r_exact.elo_bracket
    LEFT JOIN baseline_ref r_glob
        ON b.speed = r_glob.speed AND r_glob.elo_bracket = 'global'
    WHERE b.speed IN ('blitz', 'rapid');
    """
    enriched = con.execute(query).df()
    con.close()
    return enriched


def compute_peak3_metrics(
    games_df: pd.DataFrame,
    *,
    fallback_capped_wp: float,
    fallback_capped_cp: float,
    fallback_top1_pct: float,
    fallback_moves: int,
    min_game_moves: int = 8,
) -> dict:
    """Select up to 3 strongest games (ranked by Win Probability Loss ASC, Top-1 DESC)."""
    eligible = games_df[games_df["game_moves"] >= min_game_moves]
    n_elig = int(len(eligible))
    if n_elig == 0:
        return {
            "peak3_wp_loss": float(fallback_capped_wp),
            "peak3_cp_loss": float(fallback_capped_cp),
            "peak3_top1_pct": float(fallback_top1_pct),
            "peak3_games": 0,
            "eligible_games": 0,
            "peak3_moves": int(fallback_moves),
        }

    top3 = eligible.sort_values(
        by=["game_capped_wp_loss", "game_top1_pct"],
        ascending=[True, False],
    ).head(3)
    return {
        "peak3_wp_loss": float(top3["game_capped_wp_loss"].mean()),
        "peak3_cp_loss": float(top3["game_capped_cp_loss"].mean()),
        "peak3_top1_pct": float(top3["game_top1_pct"].mean()),
        "peak3_games": int(len(top3)),
        "eligible_games": n_elig,
        "peak3_moves": int(top3["game_moves"].sum()),
    }


def compute_cross_sectional_score(
    *,
    avg_capped_wp_loss: float,
    avg_capped_cp_loss: float,
    top1_pct: float,
    critical_top1_pct: float | None,
    robotic_pacing_score: float,
    moves_analyzed: int,
    exp_capped_wp_loss: float,
    exp_capped_wp_loss_std: float,
    exp_capped_cp_loss: float,
    exp_capped_cp_loss_std: float,
    exp_top1: float,
    exp_top1_std: float,
    exp_critical_top1: float,
    peak3_wp_loss: float | None = None,
    peak3_top1_pct: float | None = None,
    peak3_games: int = 0,
    eligible_games: int = 0,
    peak3_moves: int | None = None,
) -> dict:
    """Single source of truth for cross-sectional Z-scores and composite 0-100 heuristic score."""
    n_eff = min(max(int(moves_analyzed), 1), MAX_EFF_MOVES)
    se_wp = max(float(exp_capped_wp_loss_std), 0.5) / math.sqrt(n_eff)
    se_cp = max(float(exp_capped_cp_loss_std), 1.0) / math.sqrt(n_eff)
    se_top1 = max(float(exp_top1_std), 0.05) / math.sqrt(n_eff)

    z_accuracy_wp = round((float(exp_capped_wp_loss) - float(avg_capped_wp_loss)) / se_wp, 2)
    z_accuracy_cp = round((float(exp_capped_cp_loss) - float(avg_capped_cp_loss)) / se_cp, 2)
    z_top1_match = round(((float(top1_pct) / 100.0) - float(exp_top1)) / se_top1, 2)

    p3_wp = avg_capped_wp_loss if peak3_wp_loss is None else float(peak3_wp_loss)
    p3_top1 = top1_pct if peak3_top1_pct is None else float(peak3_top1_pct)
    p3_n = min(max(int(moves_analyzed if peak3_moves is None else peak3_moves), 1), MAX_PEAK3_MOVES)
    se_peak_wp = max(float(exp_capped_wp_loss_std), 0.5) / math.sqrt(p3_n)
    se_peak_top1 = max(float(exp_top1_std), 0.05) / math.sqrt(p3_n)

    order_bias = compute_order_bias(eligible_games, peak3_games)
    z_peak_wp = round(((float(exp_capped_wp_loss) - p3_wp) / se_peak_wp) - order_bias, 2)
    z_peak_top1 = round((((p3_top1 / 100.0) - float(exp_top1)) / se_peak_top1) - order_bias, 2)

    # Compare critical-position Top-1 against dedicated critical-position baseline (when >= MIN_CRITICAL_MOVES)
    if critical_top1_pct is not None and not np.isnan(critical_top1_pct):
        crit_delta = float(critical_top1_pct) - (float(exp_critical_top1) * 100.0)
    else:
        crit_delta = float(top1_pct) - (float(exp_top1) * 100.0)
    crit_excess = max(0.0, crit_delta)

    pacing_weight = 2.0 if (z_accuracy_wp > 0.5 or z_peak_wp > 1.0) else 0.4

    raw_score = (
        (max(0.0, z_accuracy_wp) * 4.5)
        + (max(0.0, z_top1_match) * 4.5)
        + (max(0.0, z_peak_wp) * 2.5)
        + (max(0.0, z_peak_top1) * 2.5)
        + (crit_excess * 0.9)
        + (float(robotic_pacing_score) * pacing_weight)
    )
    cs_score = round(float(np.clip(raw_score, 0.0, 100.0)), 1)

    return {
        "z_accuracy_wp": z_accuracy_wp,
        "z_accuracy_cp": z_accuracy_cp,
        "z_top1_match": z_top1_match,
        "z_peak_wp": z_peak_wp,
        "z_peak_top1": z_peak_top1,
        "critical_top1_delta": round(crit_delta, 2),
        "critical_top1_excess": round(crit_excess, 2),
        "cross_sectional_score": cs_score,
    }


def aggregate_game_level(enriched_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize enriched moves at (player, cohort, speed, game_id) level in chronological order."""
    if enriched_df.empty:
        return pd.DataFrame()

    rows = []
    for (player, cohort, speed, game_id), grp in enriched_df.groupby(
        ["player", "cohort", "speed", "game_id"], sort=False
    ):
        scorable = grp[grp["is_scorable"] == 1].dropna(subset=["wp_loss", "cp_loss", "top1_match"])
        if scorable.empty:
            continue

        crit = scorable[scorable["is_critical"] == 1]
        pacing = compute_robust_pacing_metrics(grp)

        rows.append({
            "player": player,
            "cohort": cohort,
            "speed": speed,
            "game_id": game_id,
            "api_order": int(grp["api_order"].min()),
            "date": str(grp["date"].iloc[0]) if "date" in grp.columns else "",
            "game_elo": int(grp["player_elo"].dropna().max()) if grp["player_elo"].notna().any() else np.nan,
            "game_moves": int(len(scorable)),
            "game_wp_loss": float(scorable["wp_loss"].mean()),
            "game_capped_wp_loss": float(scorable["capped_wp_loss"].mean()),
            "game_cp_loss": float(scorable["cp_loss"].mean()),
            "game_capped_cp_loss": float(scorable["capped_cp_loss"].mean()),
            "game_top1_pct": float(scorable["top1_match"].mean() * 100.0),
            "game_critical_moves": int(len(crit)),
            "game_critical_top1_pct": float(crit["top1_match"].mean() * 100.0) if len(crit) > 0 else np.nan,
            "game_avg_move_time": pacing["avg_move_time"],
            "game_time_cv": pacing["winsorized_time_cv"],
            "game_time_iqr": pacing["time_iqr_ratio"],
            "game_fast_recapture": pacing["fast_recapture_rate"],
            "game_complexity_corr": pacing["complexity_time_corr"],
            "exp_cp_loss": float(scorable["ref_cp_loss_mean"].mean()),
            "exp_cp_loss_std": float(scorable["ref_cp_loss_std"].mean()),
            "exp_capped_cp_loss": float(scorable["ref_capped_cp_loss_mean"].mean()),
            "exp_capped_cp_loss_std": float(scorable["ref_capped_cp_loss_std"].mean()),
            "exp_wp_loss": float(scorable["ref_wp_loss_mean"].mean()),
            "exp_wp_loss_std": float(scorable["ref_wp_loss_std"].mean()),
            "exp_capped_wp_loss": float(scorable["ref_capped_wp_loss_mean"].mean()),
            "exp_capped_wp_loss_std": float(scorable["ref_capped_wp_loss_std"].mean()),
            "exp_top1": float(scorable["ref_top1_mean"].mean()),
            "exp_top1_std": float(scorable["ref_top1_std"].mean()),
            "exp_critical_top1": float(scorable["ref_critical_top1_mean"].mean()),
            "exp_time_cv": float(grp["ref_time_cv_mean"].mean()),
            "exp_time_cv_std": float(grp["ref_time_cv_std"].mean()),
            "exp_time_iqr": float(grp["ref_time_iqr_mean"].mean()),
            "exp_time_iqr_std": float(grp["ref_time_iqr_std"].mean()),
            "exp_fast_recapture": float(grp["ref_fast_recapture_mean"].mean()),
            "exp_fast_recapture_std": float(grp["ref_fast_recapture_std"].mean()),
            "exp_complexity_corr": float(grp["ref_complexity_corr_mean"].mean()),
            "exp_complexity_corr_std": float(grp["ref_complexity_corr_std"].mean()),
        })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    return df.sort_values(by=["player", "cohort", "speed", "api_order"], ascending=[True, True, True, False]).reset_index(drop=True)


def score_profiles_cross_sectional(
    enriched_df: pd.DataFrame,
    *,
    min_evaluated_moves: int = MIN_EVALUATED_MOVES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate and score all (player, cohort, speed) profiles using unified Win-Prob + robust pacing."""
    games_df = aggregate_game_level(enriched_df)
    if enriched_df.empty or games_df.empty:
        return pd.DataFrame(), games_df

    profile_rows = []
    for (player, cohort, speed), grp in enriched_df.groupby(["player", "cohort", "speed"], sort=False):
        scorable = grp[grp["is_scorable"] == 1].dropna(subset=["wp_loss", "cp_loss", "top1_match"])
        moves_analyzed = int(len(scorable))
        if moves_analyzed < min_evaluated_moves:
            continue

        sub_games = games_df[
            (games_df["player"] == player)
            & (games_df["cohort"] == cohort)
            & (games_df["speed"] == speed)
        ]

        max_elo = int(grp["player_elo"].dropna().max()) if grp["player_elo"].notna().any() else None
        primary_bracket = str(scorable["elo_bracket"].mode().iloc[0]) if not scorable["elo_bracket"].empty else "global"
        games_analyzed = int(scorable["game_id"].nunique())

        avg_wp_loss = round(float(scorable["wp_loss"].mean()), 2)
        avg_capped_wp_loss = round(float(scorable["capped_wp_loss"].mean()), 2)
        avg_cp_loss = round(float(scorable["cp_loss"].mean()), 2)
        avg_capped_cp_loss = round(float(scorable["capped_cp_loss"].mean()), 2)
        top1_pct = round(float(scorable["top1_match"].mean() * 100.0), 2)

        crit = scorable[scorable["is_critical"] == 1]
        critical_top1_pct = (
            round(float(crit["top1_match"].mean() * 100.0), 2)
            if len(crit) >= MIN_CRITICAL_MOVES
            else np.nan
        )

        pacing = compute_robust_pacing_metrics(grp)

        exp_cp_loss = float(scorable["ref_cp_loss_mean"].mean())
        exp_capped_cp_loss = float(scorable["ref_capped_cp_loss_mean"].mean())
        exp_capped_cp_loss_std = float(scorable["ref_capped_cp_loss_std"].mean())
        exp_wp_loss = float(scorable["ref_wp_loss_mean"].mean())
        exp_capped_wp_loss = float(scorable["ref_capped_wp_loss_mean"].mean())
        exp_capped_wp_loss_std = float(scorable["ref_capped_wp_loss_std"].mean())
        exp_top1 = float(scorable["ref_top1_mean"].mean())
        exp_top1_std = float(scorable["ref_top1_std"].mean())
        exp_critical_top1 = float(scorable["ref_critical_top1_mean"].mean())
        exp_blunder_rate = (
            float(scorable["ref_blunder_rate_mean"].mean())
            if "ref_blunder_rate_mean" in scorable.columns and scorable["ref_blunder_rate_mean"].notna().any()
            else 0.12
        )
        exp_blunder_rate_std = (
            float(scorable["ref_blunder_rate_std"].mean())
            if "ref_blunder_rate_std" in scorable.columns and scorable["ref_blunder_rate_std"].notna().any()
            else 0.325
        )
        n_eff_blunder = min(max(moves_analyzed, 1), MAX_EFF_MOVES)
        se_blunder = max(exp_blunder_rate_std, 0.05) / math.sqrt(n_eff_blunder)
        blunder_rate = round(float((scorable["wp_loss"] > BLUNDER_WP_LOSS_THRESHOLD).mean()), 4)
        blunder_avoidance_z = round((exp_blunder_rate - blunder_rate) / se_blunder, 2)
        exp_time_cv = float(grp["ref_time_cv_mean"].mean())
        exp_time_cv_std = float(grp["ref_time_cv_std"].mean())
        exp_time_iqr = float(grp["ref_time_iqr_mean"].mean())
        exp_time_iqr_std = float(grp["ref_time_iqr_std"].mean())
        exp_fast_recap = float(grp["ref_fast_recapture_mean"].mean())
        exp_fast_recap_std = float(grp["ref_fast_recapture_std"].mean())
        exp_comp_corr = float(grp["ref_complexity_corr_mean"].mean())
        exp_comp_corr_std = float(grp["ref_complexity_corr_std"].mean())

        robotic_pacing = compute_robotic_pacing_score(
            pacing["winsorized_time_cv"],
            exp_time_cv,
            exp_time_cv_std,
            time_iqr_ratio=pacing["time_iqr_ratio"],
            exp_time_iqr=exp_time_iqr,
            exp_time_iqr_std=exp_time_iqr_std,
            fast_recapture_rate=pacing["fast_recapture_rate"],
            exp_fast_recapture=exp_fast_recap,
            exp_fast_recapture_std=exp_fast_recap_std,
            complexity_time_corr=pacing["complexity_time_corr"],
            exp_complexity_corr=exp_comp_corr,
            exp_complexity_corr_std=exp_comp_corr_std,
        )

        peak3 = compute_peak3_metrics(
            sub_games,
            fallback_capped_wp=avg_capped_wp_loss,
            fallback_capped_cp=avg_capped_cp_loss,
            fallback_top1_pct=top1_pct,
            fallback_moves=moves_analyzed,
        )

        cs = compute_cross_sectional_score(
            avg_capped_wp_loss=avg_capped_wp_loss,
            avg_capped_cp_loss=avg_capped_cp_loss,
            top1_pct=top1_pct,
            critical_top1_pct=None if pd.isna(critical_top1_pct) else float(critical_top1_pct),
            robotic_pacing_score=robotic_pacing,
            moves_analyzed=moves_analyzed,
            exp_capped_wp_loss=exp_capped_wp_loss,
            exp_capped_wp_loss_std=exp_capped_wp_loss_std,
            exp_capped_cp_loss=exp_capped_cp_loss,
            exp_capped_cp_loss_std=exp_capped_cp_loss_std,
            exp_top1=exp_top1,
            exp_top1_std=exp_top1_std,
            exp_critical_top1=exp_critical_top1,
            peak3_wp_loss=peak3["peak3_wp_loss"],
            peak3_top1_pct=peak3["peak3_top1_pct"],
            peak3_games=peak3["peak3_games"],
            eligible_games=peak3["eligible_games"],
            peak3_moves=peak3["peak3_moves"],
        )

        z_time_cv = (
            round((exp_time_cv - float(pacing["winsorized_time_cv"])) / max(exp_time_cv_std, 0.12), 3)
            if pacing["winsorized_time_cv"] is not None and not np.isnan(pacing["winsorized_time_cv"])
            else np.nan
        )
        z_fast_recapture = (
            round((exp_fast_recap - float(pacing["fast_recapture_rate"])) / max(exp_fast_recap_std, 0.10), 3)
            if pacing["fast_recapture_rate"] is not None and not np.isnan(pacing["fast_recapture_rate"])
            else np.nan
        )
        z_complexity_corr = (
            round((exp_comp_corr - float(pacing["complexity_time_corr"])) / max(exp_comp_corr_std, 0.10), 3)
            if pacing["complexity_time_corr"] is not None and not np.isnan(pacing["complexity_time_corr"])
            else np.nan
        )

        score_val = cs["cross_sectional_score"]
        profile_rows.append({
            "player": player,
            "cohort": cohort,
            "speed": speed,
            "max_elo": max_elo,
            "primary_bracket": primary_bracket,
            "games_analyzed": games_analyzed,
            "moves_analyzed": moves_analyzed,
            "avg_wp_loss": avg_wp_loss,
            "baseline_wp_loss": round(exp_wp_loss, 2),
            "peak3_wp_loss": round(peak3["peak3_wp_loss"], 2),
            "avg_cp_loss": avg_cp_loss,
            "baseline_cp_loss": round(exp_cp_loss, 2),
            "peak3_cp_loss": round(peak3["peak3_cp_loss"], 2),
            "top1_pct": top1_pct,
            "baseline_top1_pct": round(exp_top1 * 100.0, 2),
            "peak3_top1_pct": round(peak3["peak3_top1_pct"], 2),
            "critical_top1_pct": critical_top1_pct,
            "baseline_critical_top1_pct": round(exp_critical_top1 * 100.0, 2),
            "critical_top1_delta": cs["critical_top1_delta"],
            "critical_top1_excess": cs["critical_top1_excess"],
            "blunder_rate": blunder_rate,
            "baseline_blunder_rate": round(exp_blunder_rate, 4),
            "blunder_avoidance_z": blunder_avoidance_z,
            "avg_move_time": pacing["avg_move_time"],
            "time_cv": pacing["winsorized_time_cv"],
            "raw_time_cv": pacing["raw_time_cv"],
            "time_iqr_ratio": pacing["time_iqr_ratio"],
            "fast_recapture_rate": pacing["fast_recapture_rate"],
            "complexity_time_corr": pacing["complexity_time_corr"],
            "z_accuracy_wp": cs["z_accuracy_wp"],
            "z_accuracy_cp": cs["z_accuracy_cp"],
            "z_top1_match": cs["z_top1_match"],
            "z_peak_wp": cs["z_peak_wp"],
            "z_peak_top1": cs["z_peak_top1"],
            "z_time_cv": z_time_cv,
            "z_fast_recapture": z_fast_recapture,
            "z_complexity_corr": z_complexity_corr,
            "robotic_pacing_score": robotic_pacing,
            "cross_sectional_score": score_val,
            "fraud_risk_score": score_val,
            "risk_tier": classify_risk_tier(score_val),
        })

    if not profile_rows:
        return pd.DataFrame(), games_df

    ranking_df = pd.DataFrame(profile_rows).sort_values(
        by=["fraud_risk_score", "player", "speed"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    return ranking_df, games_df


def extract_top_anomalous_games(
    enriched_df: pd.DataFrame,
    *,
    top_n: int = 5,
    min_game_moves: int = 6,
) -> pd.DataFrame:
    """Return top-N most anomalous games per (player, speed) with Lichess URL, accuracy vs expected, and flagged moves."""
    if enriched_df.empty:
        return pd.DataFrame()

    rows = []
    for (player, speed, game_id), grp in enriched_df.groupby(["player", "speed", "game_id"], sort=False):
        scorable = grp[grp["is_scorable"] == 1].dropna(subset=["wp_loss", "top1_match"])
        if len(scorable) < min_game_moves:
            continue

        game_wp = float(scorable["wp_loss"].mean())
        exp_wp = (
            float(scorable["ref_wp_loss_mean"].mean())
            if "ref_wp_loss_mean" in scorable.columns and scorable["ref_wp_loss_mean"].notna().any()
            else game_wp
        )
        game_top1 = float(scorable["top1_match"].mean() * 100.0)
        exp_top1 = (
            float(scorable["ref_top1_mean"].mean() * 100.0)
            if "ref_top1_mean" in scorable.columns and scorable["ref_top1_mean"].notna().any()
            else game_top1
        )
        game_blunder = float((scorable["wp_loss"] > BLUNDER_WP_LOSS_THRESHOLD).mean())

        flagged = scorable[(scorable["is_critical"] == 1) & (scorable["top1_match"] == 1)]
        if flagged.empty:
            flagged = scorable[scorable["top1_match"] == 1]
        move_nums = sorted({int(m) for m in flagged["move_number"].dropna().tolist()})[:8] if "move_number" in flagged.columns else []

        gid_clean = str(game_id).strip()
        rows.append({
            "player": str(player).lower(),
            "speed": str(speed).lower(),
            "game_id": gid_clean,
            "lichess_url": f"https://lichess.org/{gid_clean}" if gid_clean else "",
            "date": str(grp["date"].iloc[0]) if "date" in grp.columns else "",
            "scorable_moves": int(len(scorable)),
            "game_wp_loss": round(game_wp, 2),
            "exp_wp_loss": round(exp_wp, 2),
            "wp_loss_delta": round(exp_wp - game_wp, 2),
            "game_top1_pct": round(game_top1, 1),
            "exp_top1_pct": round(exp_top1, 1),
            "game_blunder_rate": round(game_blunder, 3),
            "flagged_moves": ",".join(str(m) for m in move_nums),
        })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).sort_values(
        by=["player", "speed", "wp_loss_delta", "game_top1_pct"],
        ascending=[True, True, False, False],
    )
    return df.groupby(["player", "speed"], sort=False).head(top_n).reset_index(drop=True)


# ==============================================================================
# TEMPORAL SELF-BASELINE ANALYSIS (INDIVIDUAL LOOKUP)
# ==============================================================================

def _robust_scale(series: pd.Series, floor: float) -> tuple[float, float]:
    """Compute median and consistency-adjusted MAD with a minimum noise floor."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return np.nan, floor
    med = float(clean.median())
    mad = float((clean - med).abs().median())
    sigma_hat = max(1.4826 * mad, floor)
    return med, sigma_hat


def evaluate_self_baseline(
    games_df: pd.DataFrame,
    recent_window: int = DEFAULT_RECENT_WINDOW,
    min_history_games: int = MIN_HISTORY_GAMES,
    min_recent_games: int = MIN_RECENT_GAMES,
) -> dict:
    """Compare recent game window against strictly prior games using Median/MAD + multi-pillar gate."""
    total_games = len(games_df)
    min_total_required = min_history_games + min_recent_games

    if total_games < min_total_required:
        return {
            "temporal_status": "INSUFFICIENT_HISTORY",
            "historical_games": total_games,
            "recent_games": 0,
            "historical_wp_loss": np.nan,
            "recent_wp_loss": np.nan,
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
            "wp_loss_improvement": np.nan,
            "cp_loss_improvement": np.nan,
            "top1_improvement": np.nan,
            "critical_top1_improvement": np.nan,
            "time_cv_shift": np.nan,
            "temporal_anomaly_score": np.nan,
            "behavior_change_flag": False,
            "recent_cs_score": np.nan,
        }

    w_recent = min(recent_window, max(min_recent_games, total_games // 3))
    hist_df = games_df.iloc[: total_games - w_recent]
    rec_df = games_df.iloc[total_games - w_recent :]

    n_hist = len(hist_df)
    n_rec = len(rec_df)
    eff_n = math.sqrt(min(n_rec, 10))

    def _period_summary(sub: pd.DataFrame) -> dict:
        w = sub["game_moves"].clip(lower=1)
        avg_wp = float(np.average(sub["game_wp_loss"], weights=w))
        avg_capped_wp = float(np.average(sub["game_capped_wp_loss"], weights=w))
        avg_cp = float(np.average(sub["game_cp_loss"], weights=w))
        avg_capped_cp = float(np.average(sub["game_capped_cp_loss"], weights=w))
        top1 = float(np.average(sub["game_top1_pct"], weights=w))
        avg_t = float(np.average(sub["game_avg_move_time"].fillna(0.0), weights=w))
        exp_t_cv = float(np.average(sub["exp_time_cv"], weights=w))
        exp_t_cv_std = float(np.average(sub["exp_time_cv_std"], weights=w))

        crit_sub = sub.dropna(subset=["game_critical_top1_pct", "game_critical_moves"])
        if not crit_sub.empty and crit_sub["game_critical_moves"].sum() > 0:
            crit_top1 = float(np.average(crit_sub["game_critical_top1_pct"], weights=crit_sub["game_critical_moves"]))
        else:
            crit_top1 = np.nan

        cv_sub = sub.dropna(subset=["game_time_cv"])
        def _wmean(col: str, default: float = np.nan) -> float:
            if col not in sub.columns:
                return default
            valid = sub.dropna(subset=[col])
            if valid.empty:
                return default
            return float(np.average(valid[col], weights=valid["game_moves"].clip(lower=1)))

        if not cv_sub.empty:
            t_cv = float(np.average(cv_sub["game_time_cv"], weights=cv_sub["game_moves"].clip(lower=1)))
            t_iqr = _wmean("game_time_iqr")
            t_recap = _wmean("game_fast_recapture")
            t_corr = _wmean("game_complexity_corr")
            rob = compute_robotic_pacing_score(
                t_cv,
                exp_t_cv,
                exp_t_cv_std,
                time_iqr_ratio=None if np.isnan(t_iqr) else t_iqr,
                exp_time_iqr=_wmean("exp_time_iqr", 1.10),
                exp_time_iqr_std=_wmean("exp_time_iqr_std", 0.35),
                fast_recapture_rate=None if np.isnan(t_recap) else t_recap,
                exp_fast_recapture=_wmean("exp_fast_recapture", 0.65),
                exp_fast_recapture_std=_wmean("exp_fast_recapture_std", 0.20),
                complexity_time_corr=None if np.isnan(t_corr) else t_corr,
                exp_complexity_corr=_wmean("exp_complexity_corr", 0.15),
                exp_complexity_corr_std=_wmean("exp_complexity_corr_std", 0.15),
            )
        else:
            t_cv = np.nan
            rob = 0.0

        return {
            "avg_wp_loss": round(avg_wp, 2),
            "avg_capped_wp_loss": round(avg_capped_wp, 2),
            "avg_cp_loss": round(avg_cp, 2),
            "avg_capped_cp_loss": round(avg_capped_cp, 2),
            "top1_pct": round(top1, 2),
            "critical_top1_pct": round(crit_top1, 2) if not np.isnan(crit_top1) else np.nan,
            "avg_move_time": round(avg_t, 2),
            "time_cv": round(t_cv, 3) if not np.isnan(t_cv) else np.nan,
            "robotic_pacing": rob,
            "moves_analyzed": int(sub["game_moves"].sum()),
            "exp_capped_wp_loss": float(np.average(sub["exp_capped_wp_loss"], weights=w)),
            "exp_capped_wp_loss_std": float(np.average(sub["exp_capped_wp_loss_std"], weights=w)),
            "exp_capped_cp_loss": float(np.average(sub["exp_capped_cp_loss"], weights=w)),
            "exp_capped_cp_loss_std": float(np.average(sub["exp_capped_cp_loss_std"], weights=w)),
            "exp_top1": float(np.average(sub["exp_top1"], weights=w)),
            "exp_top1_std": float(np.average(sub["exp_top1_std"], weights=w)),
            "exp_critical_top1": float(np.average(sub["exp_critical_top1"], weights=w)),
        }

    h_sum = _period_summary(hist_df)
    r_sum = _period_summary(rec_df)

    med_wp, sig_wp = _robust_scale(hist_df["game_wp_loss"], floor=1.2)
    med_top1, sig_top1 = _robust_scale(hist_df["game_top1_pct"], floor=4.0)
    med_crit, sig_crit = _robust_scale(hist_df["game_critical_top1_pct"], floor=5.0)
    med_time, sig_time = _robust_scale(hist_df["game_avg_move_time"], floor=0.8)
    med_cv, sig_cv = _robust_scale(hist_df["game_time_cv"], floor=0.08)

    z_wp = (med_wp - r_sum["avg_wp_loss"]) / (sig_wp / eff_n)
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

    z_time = abs(r_sum["avg_move_time"] - med_time) / (sig_time / eff_n) if not np.isnan(med_time) else 0.0

    precision_pillar_z = max(z_wp, z_top1)
    critical_pillar_z = z_crit
    clock_pillar_z = max(z_cv, 0.7 * z_time)

    active_pillars = int(precision_pillar_z >= 2.0) + int(critical_pillar_z >= 2.0) + int(clock_pillar_z >= 2.0)
    concordance_mult = 0.35 if active_pillars <= 1 else (0.80 if active_pillars == 2 else 1.00)
    sample_weight = min(1.0, n_hist / 25.0) * min(1.0, n_rec / 10.0)

    raw_temporal = (
        12.0 * max(0.0, z_wp - 1.0)
        + 12.0 * max(0.0, z_top1 - 1.0)
        + 10.0 * max(0.0, z_crit - 1.0)
        + 14.0 * max(0.0, z_cv - 1.0)
        + 6.0 * max(0.0, z_time - 1.2)
    )
    temporal_score = round(float(np.clip(raw_temporal * concordance_mult * sample_weight, 0.0, 100.0)), 1)

    wp_imp = round(h_sum["avg_wp_loss"] - r_sum["avg_wp_loss"], 2)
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

    practical_accuracy_jump = (wp_imp >= 1.5) or (cp_imp >= 8.0) or (top1_imp >= 6.0)
    behavior_change_flag = bool(
        temporal_score >= 55.0
        and active_pillars >= 2
        and precision_pillar_z >= 2.0
        and practical_accuracy_jump
    )

    rec_peak3 = compute_peak3_metrics(
        rec_df,
        fallback_capped_wp=r_sum["avg_capped_wp_loss"],
        fallback_capped_cp=r_sum["avg_capped_cp_loss"],
        fallback_top1_pct=r_sum["top1_pct"],
        fallback_moves=r_sum["moves_analyzed"],
    )
    rec_cs = compute_cross_sectional_score(
        avg_capped_wp_loss=r_sum["avg_capped_wp_loss"],
        avg_capped_cp_loss=r_sum["avg_capped_cp_loss"],
        top1_pct=r_sum["top1_pct"],
        critical_top1_pct=None if np.isnan(r_sum["critical_top1_pct"]) else r_sum["critical_top1_pct"],
        robotic_pacing_score=r_sum["robotic_pacing"],
        moves_analyzed=r_sum["moves_analyzed"],
        exp_capped_wp_loss=r_sum["exp_capped_wp_loss"],
        exp_capped_wp_loss_std=r_sum["exp_capped_wp_loss_std"],
        exp_capped_cp_loss=r_sum["exp_capped_cp_loss"],
        exp_capped_cp_loss_std=r_sum["exp_capped_cp_loss_std"],
        exp_top1=r_sum["exp_top1"],
        exp_top1_std=r_sum["exp_top1_std"],
        exp_critical_top1=r_sum["exp_critical_top1"],
        peak3_wp_loss=rec_peak3["peak3_wp_loss"],
        peak3_top1_pct=rec_peak3["peak3_top1_pct"],
        peak3_games=rec_peak3["peak3_games"],
        eligible_games=rec_peak3["eligible_games"],
        peak3_moves=rec_peak3["peak3_moves"],
    )

    return {
        "temporal_status": "SUFFICIENT_HISTORY",
        "historical_games": n_hist,
        "recent_games": n_rec,
        "historical_wp_loss": h_sum["avg_wp_loss"],
        "recent_wp_loss": r_sum["avg_wp_loss"],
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
        "wp_loss_improvement": wp_imp,
        "cp_loss_improvement": cp_imp,
        "top1_improvement": top1_imp,
        "critical_top1_improvement": crit_imp,
        "time_cv_shift": cv_shift,
        "temporal_anomaly_score": temporal_score,
        "behavior_change_flag": behavior_change_flag,
        "recent_cs_score": rec_cs["cross_sectional_score"],
    }


def score_player_with_temporal(
    moves_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    *,
    recent_window: int = DEFAULT_RECENT_WINDOW,
    min_history_games: int = MIN_HISTORY_GAMES,
    min_evaluated_moves: int = MIN_EVALUATED_MOVES,
) -> pd.DataFrame:
    """Evaluate a single player's moves using unified cross-sectional + temporal self-baseline scoring."""
    enriched = enrich_moves_with_baseline(moves_df, baseline_df)
    cs_df, games_all_df = score_profiles_cross_sectional(enriched, min_evaluated_moves=min_evaluated_moves)
    if cs_df.empty:
        return pd.DataFrame()

    output_rows = []
    for row in cs_df.to_dict(orient="records"):
        sub_games = (
            games_all_df[
                (games_all_df["player"] == row["player"])
                & (games_all_df["cohort"] == row["cohort"])
                & (games_all_df["speed"] == row["speed"])
            ]
            .sort_values(by="api_order", ascending=False)
            .reset_index(drop=True)
        )

        temp_metrics = evaluate_self_baseline(
            sub_games,
            recent_window=recent_window,
            min_history_games=min_history_games,
            min_recent_games=MIN_RECENT_GAMES,
        )

        cs_score = float(row["cross_sectional_score"])
        if temp_metrics["temporal_status"] == "SUFFICIENT_HISTORY":
            t_score = float(temp_metrics["temporal_anomaly_score"])
            rec_cs = float(temp_metrics["recent_cs_score"])
            effective_cs = (0.40 * cs_score) + (0.60 * rec_cs) if t_score >= 35.0 else cs_score
            if temp_metrics["behavior_change_flag"]:
                temporal_boost = 0.30 * t_score
            elif t_score > 35.0:
                temporal_boost = 0.12 * (t_score - 35.0)
            else:
                temporal_boost = 0.0
            final_score = round(float(np.clip(effective_cs + temporal_boost, 0.0, 100.0)), 1)
        else:
            final_score = cs_score

        merged = dict(row)
        merged.update({
            "temporal_status": temp_metrics["temporal_status"],
            "historical_games": temp_metrics["historical_games"],
            "recent_games": temp_metrics["recent_games"],
            "historical_wp_loss": temp_metrics["historical_wp_loss"],
            "recent_wp_loss": temp_metrics["recent_wp_loss"],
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
            "wp_loss_improvement": temp_metrics["wp_loss_improvement"],
            "cp_loss_improvement": temp_metrics["cp_loss_improvement"],
            "top1_improvement": temp_metrics["top1_improvement"],
            "critical_top1_improvement": temp_metrics["critical_top1_improvement"],
            "time_cv_shift": temp_metrics["time_cv_shift"],
            "temporal_anomaly_score": temp_metrics["temporal_anomaly_score"],
            "behavior_change_flag": temp_metrics["behavior_change_flag"],
            "cross_sectional_score": cs_score,
            "fraud_risk_score": final_score,
            "risk_tier": classify_risk_tier(final_score),
        })
        output_rows.append(merged)

    return pd.DataFrame(output_rows).sort_values(
        by=["fraud_risk_score", "player", "speed"],
        ascending=[False, True, True],
    ).reset_index(drop=True)


# ==============================================================================
# CALIBRATED PLAYER-GROUPED SUPERVISED CLASSIFIER
# ==============================================================================

# Speed- and Elo-normalized, low-collinearity feature set (no is_rapid or raw avg_move_time confounds)
CLASSIFIER_FEATURES = [
    "z_accuracy_wp",
    "z_peak_wp",
    "critical_top1_delta",
    "z_time_cv",
    "z_fast_recapture",
    "z_complexity_corr",
]


def format_ml_calibration_note(eval_json_path: str | Path = CLASSIFIER_EVAL_JSON) -> str:
    """Build dynamic balanced-cohort calibration note from classifier_eval.json."""
    path = Path(eval_json_path)
    if path.is_file():
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            n_ch = data.get("n_cheater_profiles")
            n_co = data.get("n_control_profiles")
            if isinstance(n_ch, int) and isinstance(n_co, int) and (n_ch + n_co) > 0:
                return (
                    f"ml_cheating_prob is a balanced-cohort score calibrated on "
                    f"{n_ch} cheaters / {n_co} controls, not real-world Lichess prevalence."
                )
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    return (
        "ml_cheating_prob is a balanced-cohort score calibrated on the labeled "
        "training sample, not real-world Lichess prevalence."
    )


def _build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    feat = pd.DataFrame(index=df.index)
    for col in CLASSIFIER_FEATURES:
        if col in df.columns:
            feat[col] = pd.to_numeric(df[col], errors="coerce")
        elif col == "critical_top1_delta" and "critical_top1_excess" in df.columns:
            feat[col] = pd.to_numeric(df["critical_top1_excess"], errors="coerce")
        else:
            feat[col] = np.nan
    return feat


def _make_logistic_regression(reg_c: float = 0.5, **kwargs) -> LogisticRegression:
    """Instantiate LogisticRegression cleanly across scikit-learn <1.10 (C) and >=1.10 (alpha)."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=1.0 / reg_c, **kwargs)
    return LogisticRegression(C=reg_c, **kwargs)


def _recall_at_max_fpr(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float) -> float:
    """Return maximum recall (TPR) achievable at FPR <= max_fpr."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = tpr[fpr <= max_fpr]
    return round(float(valid.max()), 4) if len(valid) > 0 else 0.0


def _compute_eval_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Compute ROC-AUC, PR-AUC, Recall@1%FPR, Recall@5%FPR, and Brier score."""
    probs = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    return {
        "n_profiles": int(len(y_true)),
        "n_cheaters": int(np.sum(y_true == 1)),
        "n_controls": int(np.sum(y_true == 0)),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "recall_at_1pct_fpr": _recall_at_max_fpr(y_true, probs, 0.01),
        "recall_at_5pct_fpr": _recall_at_max_fpr(y_true, probs, 0.05),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
    }


def _compute_within_speed_metrics(speeds: np.ndarray, y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Compute evaluation metrics separately for Blitz and Rapid when both classes are present."""
    out = {}
    for sp in ("blitz", "rapid"):
        mask = speeds == sp
        y_sp = y_true[mask]
        if len(y_sp) == 0 or len(np.unique(y_sp)) < 2:
            continue
        out[sp] = _compute_eval_metrics(y_sp, y_prob[mask])
    return out


def _fit_nested_calibrated(
    builder,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    groups_tr: np.ndarray | None = None,
):
    """Fit Platt sigmoid calibration strictly out-of-fold inside the training split.

    Uses StratifiedGroupKFold when groups_tr is supplied so a player's Blitz and Rapid
    profiles never split across inner calibration folds.
    """
    if groups_tr is not None:
        g_arr = np.asarray(groups_tr)
        pos_groups = len(np.unique(g_arr[y_tr == 1]))
        neg_groups = len(np.unique(g_arr[y_tr == 0]))
        inner_splits = min(3, pos_groups, neg_groups)
        if inner_splits >= 2:
            inner_cv = list(StratifiedGroupKFold(n_splits=inner_splits).split(X_tr, y_tr, g_arr))
            cal = CalibratedClassifierCV(estimator=builder(), method="sigmoid", cv=inner_cv)
            cal.fit(X_tr, y_tr)
            return cal
    else:
        min_class = int(min(np.sum(y_tr == 1), np.sum(y_tr == 0)))
        inner_splits = min(3, min_class)
        if inner_splits >= 2:
            inner_cv = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=42)
            cal = CalibratedClassifierCV(estimator=builder(), method="sigmoid", cv=inner_cv)
            cal.fit(X_tr, y_tr)
            return cal
    est = builder()
    est.fit(X_tr, y_tr)
    return est


def load_classifier_artifact(model_path: str | Path = CLASSIFIER_MODEL_PATH) -> dict | None:
    """Load serialized calibrated classifier artifact if present and valid on disk."""
    path = Path(model_path)
    if not path.is_file():
        return None
    try:
        artifact = joblib.load(path)
    except Exception as exc:
        warnings.warn(f"Failed to load classifier artifact {path}: {exc}", RuntimeWarning, stacklevel=2)
        return None
    if (
        not isinstance(artifact, dict)
        or not isinstance(artifact.get("features"), list)
        or not artifact["features"]
        or not hasattr(artifact.get("model"), "predict_proba")
    ):
        warnings.warn(f"Invalid classifier artifact schema in {path}; ignoring model.", RuntimeWarning, stacklevel=2)
        return None
    return artifact


def predict_ml_cheating_prob(
    profile_df: pd.DataFrame,
    model_path: str | Path = CLASSIFIER_MODEL_PATH,
) -> pd.DataFrame:
    """Attach ml_cheating_prob and ml_risk_score to a scored profile DataFrame using the saved model."""
    out = profile_df.copy()
    artifact = load_classifier_artifact(model_path)
    if artifact is None or out.empty:
        out["ml_cheating_prob"] = np.nan
        out["ml_risk_score"] = np.nan
        return out

    features = artifact["features"]
    X = pd.DataFrame(index=out.index)
    for col in features:
        if col in out.columns:
            X[col] = pd.to_numeric(out[col], errors="coerce")
        elif col == "critical_top1_delta" and "critical_top1_excess" in out.columns:
            X[col] = pd.to_numeric(out["critical_top1_excess"], errors="coerce")
        else:
            X[col] = np.nan
    probs = artifact["model"].predict_proba(X)[:, 1]
    out["ml_cheating_prob"] = np.round(probs, 4)
    out["ml_risk_score"] = np.round(probs * 100.0, 1)
    return out


def fit_and_evaluate_classifier(
    ranking_df: pd.DataFrame,
    *,
    n_splits: int = 5,
    model_out_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Fit player-grouped CV nested-calibrated classifiers and attach ml_cheating_prob to ranking_df."""
    result_df = ranking_df.copy()
    result_df["ml_cheating_prob"] = np.nan
    result_df["ml_risk_score"] = np.nan

    labeled_mask = result_df["cohort"].isin(["cheater_1", "control_0"])
    labeled = result_df[labeled_mask].copy()

    if labeled.empty:
        return result_df, {"status": "SKIPPED", "reason": "No labeled profiles available."}

    y = (labeled["cohort"] == "cheater_1").astype(int).to_numpy()
    groups = labeled["player"].astype(str).to_numpy()
    speeds = labeled["speed"].astype(str).str.lower().to_numpy()
    n_pos_players = int(labeled.loc[labeled["cohort"] == "cheater_1", "player"].nunique())
    n_neg_players = int(labeled.loc[labeled["cohort"] == "control_0", "player"].nunique())

    eff_splits = min(n_splits, n_pos_players, n_neg_players)
    if eff_splits < 2:
        return result_df, {"status": "SKIPPED", "reason": "Insufficient distinct players per class for GroupKFold."}

    X_all = _build_feature_matrix(result_df)
    X_lab = X_all.loc[labeled.index]

    models = {
        "logistic_regression": lambda: Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("clf", _make_logistic_regression(reg_c=0.5, class_weight="balanced", max_iter=1000, random_state=42)),
        ]),
        "hist_gradient_boosting": lambda: Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("clf", HistGradientBoostingClassifier(
                max_depth=3,
                min_samples_leaf=8,
                l2_regularization=2.0,
                learning_rate=0.05,
                max_iter=120,
                random_state=42,
            )),
        ]),
    }

    sgkf = StratifiedGroupKFold(n_splits=eff_splits)
    folds = list(sgkf.split(X_lab, y, groups))

    heuristic_scores = np.clip(labeled["fraud_risk_score"].to_numpy(dtype=float) / 100.0, 0.0, 1.0)
    eval_report = {
        "status": "OK",
        "cv_strategy": f"StratifiedGroupKFold(n_splits={eff_splits}, group=player) + nested grouped CalibratedClassifierCV(sigmoid)",
        "n_labeled_profiles": int(len(labeled)),
        "n_cheater_profiles": int(y.sum()),
        "n_control_profiles": int((1 - y).sum()),
        "n_cheater_players": n_pos_players,
        "n_control_players": n_neg_players,
        "features": CLASSIFIER_FEATURES,
        "heuristic_baseline": {
            **_compute_eval_metrics(y, heuristic_scores),
            "within_speed": _compute_within_speed_metrics(speeds, y, heuristic_scores),
        },
        "models": {},
    }

    best_name = None
    best_key = (-1.0, -1.0)
    best_oof_cal = None

    for name, builder in models.items():
        oof_raw = np.zeros(len(labeled), dtype=float)
        oof_cal = np.zeros(len(labeled), dtype=float)

        for tr_idx, va_idx in folds:
            raw_est = builder()
            raw_est.fit(X_lab.iloc[tr_idx], y[tr_idx])
            oof_raw[va_idx] = raw_est.predict_proba(X_lab.iloc[va_idx])[:, 1]

            cal_est = _fit_nested_calibrated(builder, X_lab.iloc[tr_idx], y[tr_idx], groups_tr=groups[tr_idx])
            oof_cal[va_idx] = cal_est.predict_proba(X_lab.iloc[va_idx])[:, 1]

        overall = _compute_eval_metrics(y, oof_cal)
        eval_report["models"][name] = {
            "oof_roc_auc": overall["roc_auc"],
            "oof_pr_auc": overall["pr_auc"],
            "oof_recall_at_1pct_fpr": overall["recall_at_1pct_fpr"],
            "oof_recall_at_5pct_fpr": overall["recall_at_5pct_fpr"],
            "oof_brier_score": overall["brier_score"],
            "oof_raw_roc_auc": round(float(roc_auc_score(y, oof_raw)), 4),
            "within_speed": _compute_within_speed_metrics(speeds, y, oof_cal),
        }

        if (overall["roc_auc"], overall["pr_auc"]) > best_key:
            best_key = (overall["roc_auc"], overall["pr_auc"])
            best_name = name
            best_oof_cal = oof_cal

    eval_report["selected_model"] = best_name

    # Attach leak-free out-of-fold calibrated probabilities to labeled profiles
    result_df.loc[labeled.index, "ml_cheating_prob"] = np.round(best_oof_cal, 4)

    # Fit nested-calibrated selected model on all labeled data to score unlabeled profiles & persist artifact
    full_cal = _fit_nested_calibrated(models[best_name], X_lab, y, groups_tr=groups)

    unlabeled_mask = ~labeled_mask
    if unlabeled_mask.any():
        unlab_cal = full_cal.predict_proba(X_all.loc[unlabeled_mask])[:, 1]
        result_df.loc[unlabeled_mask, "ml_cheating_prob"] = np.round(unlab_cal, 4)

    result_df["ml_risk_score"] = np.round(result_df["ml_cheating_prob"] * 100.0, 1)

    if model_out_path is not None:
        out_p = Path(model_out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model_name": best_name,
                "features": list(CLASSIFIER_FEATURES),
                "model": full_cal,
                "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            out_p,
        )

    # Record standardized logistic regression coefficients for transparent interpretability
    lr_full = models["logistic_regression"]()
    lr_full.fit(X_lab, y)
    coefs = lr_full.named_steps["clf"].coef_[0]
    eval_report["logistic_feature_weights"] = {
        feat: round(float(w), 4)
        for feat, w in sorted(zip(CLASSIFIER_FEATURES, coefs), key=lambda kv: abs(kv[1]), reverse=True)
    }

    return result_df, eval_report


# ==============================================================================
# INDIVIDUAL LOOKUP PERSISTENCE
# ==============================================================================

def save_custom_player_result(
    result_df: pd.DataFrame,
    csv_path: str | Path = CUSTOM_CHECK_CSV,
) -> pd.DataFrame:
    """Persist individual player lookup results with UTC timestamp and deduplication by (player, speed)."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    stamped = result_df.copy()
    stamped["checked_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if path.is_file():
        prev = pd.read_csv(path)
        combined = pd.concat([prev, stamped], ignore_index=True)
        if "player" in combined.columns and "speed" in combined.columns:
            combined = combined.drop_duplicates(subset=["player", "speed"], keep="last").reset_index(drop=True)
    else:
        combined = stamped

    combined.to_csv(path, index=False)
    return combined
