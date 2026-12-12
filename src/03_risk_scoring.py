import os
import json
import duckdb
import pandas as pd

MOVES_PARQUET = "data/processed/moves_dataset.parquet"
BASELINE_JSON = "data/reference/baseline_stats.json"
OUT_RANKING_CSV = "data/processed/player_risk_ranking.csv"
OUT_SCORED_PARQUET = "data/processed/scored_moves.parquet"

MIN_EVALUATED_MOVES = 25  # minimum non-opening moves (~1 full game) so brand-new accounts are scored


# ------------------------------------------------------------------------------
# 1. LOAD FROZEN BASELINE BENCHMARKS
# ------------------------------------------------------------------------------
def load_baseline_df(json_path: str) -> pd.DataFrame:
    """flatten baseline_stats.json into a tabular dataframe for duckdb joins."""
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Baseline file not found at {json_path}. Run 00_build_baseline.py first.")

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
                "ref_time_cv_std": max(metrics.get("time_cv_std", 0.25), 0.15)
            })
    if missing_capped:
        print("[!] Warning: baseline_stats.json lacks capped_cp_loss stats; falling back to uncapped values. Rebuild with 00_build_baseline.py --force.")
    if missing_time_cv:
        print("[!] Warning: baseline_stats.json lacks time_cv stats; falling back to fixed defaults (1.15 / 0.25). Rebuild with 00_build_baseline.py --force.")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------
# 2. DUCKDB FEATURE AGGREGATION & Z-SCORE RISK MODEL
# ------------------------------------------------------------------------------
def compute_risk_scores():
    if not os.path.exists(MOVES_PARQUET):
        print(f"[!] {MOVES_PARQUET} not found. Run 02_extract_features.py first.")
        return

    baseline_df = load_baseline_df(BASELINE_JSON)
    con = duckdb.connect(database=":memory:")
    con.register("baseline_ref", baseline_df)

    moves_cols = {
        row[0] for row in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{MOVES_PARQUET}')").fetchall()
    }
    base_select = "* EXCLUDE (speed)" if "speed" in moves_cols else "*"

    # enrich move-level data with lichess glicko-2 brackets, speed category, and capped cp_loss
    enrich_query = f"""
    CREATE TABLE enriched_moves AS
    WITH base AS (
        SELECT
            {base_select},
            "group" AS cohort,
            LEAST(cp_loss, 150.0) AS capped_cp_loss,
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
        FROM read_parquet('{MOVES_PARQUET}')
    )
    SELECT
        b.*,
        COALESCE(r_exact.ref_cp_loss_mean, r_glob.ref_cp_loss_mean) AS ref_cp_loss_mean,
        COALESCE(r_exact.ref_cp_loss_std, r_glob.ref_cp_loss_std)   AS ref_cp_loss_std,
        COALESCE(r_exact.ref_capped_cp_loss_mean, r_glob.ref_capped_cp_loss_mean) AS ref_capped_cp_loss_mean,
        COALESCE(r_exact.ref_capped_cp_loss_std, r_glob.ref_capped_cp_loss_std)   AS ref_capped_cp_loss_std,
        COALESCE(r_exact.ref_top1_mean, r_glob.ref_top1_mean)       AS ref_top1_mean,
        COALESCE(r_exact.ref_top1_std, r_glob.ref_top1_std)         AS ref_top1_std,
        COALESCE(r_exact.ref_time_mean, r_glob.ref_time_mean)       AS ref_time_mean,
        COALESCE(r_exact.ref_time_std, r_glob.ref_time_std)         AS ref_time_std,
        COALESCE(r_exact.ref_time_cv_mean, r_glob.ref_time_cv_mean) AS ref_time_cv_mean,
        COALESCE(r_exact.ref_time_cv_std, r_glob.ref_time_cv_std)   AS ref_time_cv_std
    FROM base b
    LEFT JOIN baseline_ref r_exact
        ON b.speed = r_exact.speed AND b.elo_bracket = r_exact.elo_bracket
    LEFT JOIN baseline_ref r_glob
        ON b.speed = r_glob.speed AND r_glob.elo_bracket = 'global';
    """
    con.execute(enrich_query)

    # export enriched moves for downstream drill-down visuals
    con.execute(f"COPY enriched_moves TO '{OUT_SCORED_PARQUET}' (FORMAT PARQUET);")

    # aggregate at game level first to detect selective cheating bursts, then at player-speed level
    ranking_query = f"""
    WITH game_stats AS (
        SELECT
            player,
            cohort,
            speed,
            game_id,
            COUNT(*) AS game_moves,
            AVG(capped_cp_loss) AS game_cp_loss,
            AVG(top1_match) * 100.0 AS game_top1_pct,
            AVG(ref_cp_loss_mean) AS game_exp_cp_loss,
            AVG(ref_top1_mean) * 100.0 AS game_exp_top1_pct,
            COUNT(*) OVER (PARTITION BY player, cohort, speed) AS eligible_games,
            ROW_NUMBER() OVER (
                PARTITION BY player, cohort, speed
                ORDER BY AVG(capped_cp_loss) ASC, AVG(top1_match) DESC
            ) AS best_game_rank
        FROM enriched_moves
        GROUP BY player, cohort, speed, game_id
        HAVING COUNT(*) >= 10
    ),
    peak_games AS (
        SELECT
            player,
            cohort,
            speed,
            COUNT(*) AS peak3_games,
            MAX(eligible_games) AS eligible_games,
            SUM(game_moves) AS peak3_moves,
            AVG(game_cp_loss) AS peak3_cp_loss,
            AVG(game_top1_pct) AS peak3_top1_pct,
            AVG(game_exp_cp_loss) AS peak3_exp_cp_loss,
            AVG(game_exp_top1_pct) AS peak3_exp_top1_pct
        FROM game_stats
        WHERE best_game_rank <= 3
        GROUP BY player, cohort, speed
    ),
    player_stats AS (
        SELECT
            m.player,
            m.cohort,
            m.speed,
            MAX(TRY_CAST(m.player_elo AS INTEGER)) AS max_elo,
            MODE(m.elo_bracket) AS primary_bracket,
            COUNT(DISTINCT m.game_id) AS games_analyzed,
            COUNT(*) AS moves_analyzed,
            ROUND(AVG(m.cp_loss), 2) AS avg_cp_loss,
            ROUND(AVG(m.capped_cp_loss), 2) AS avg_capped_cp_loss,
            ROUND(AVG(m.top1_match) * 100, 2) AS top1_pct,
            ROUND(AVG(CASE WHEN ABS(m.best_cp) <= 150 AND m.move_number > 12 THEN m.top1_match END) * 100, 2) AS critical_top1_pct,
            ROUND(AVG(m.move_time), 2) AS avg_move_time,
            ROUND(STDDEV_SAMP(m.move_time) / NULLIF(AVG(m.move_time), 0), 3) AS time_cv,
            AVG(m.ref_cp_loss_mean) AS exp_cp_loss,
            AVG(m.ref_cp_loss_std) AS exp_cp_loss_std,
            AVG(m.ref_capped_cp_loss_mean) AS exp_capped_cp_loss,
            AVG(m.ref_capped_cp_loss_std) AS exp_capped_cp_loss_std,
            AVG(m.ref_top1_mean) AS exp_top1,
            AVG(m.ref_top1_std) AS exp_top1_std,
            AVG(m.ref_time_cv_mean) AS exp_time_cv,
            AVG(m.ref_time_cv_std) AS exp_time_cv_std,
            COALESCE(MAX(p.peak3_cp_loss), AVG(m.capped_cp_loss)) AS peak3_cp_loss,
            COALESCE(MAX(p.peak3_top1_pct), AVG(m.top1_match) * 100.0) AS peak3_top1_pct,
            COALESCE(MAX(p.peak3_games), 0) AS peak3_games,
            COALESCE(MAX(p.eligible_games), 0) AS eligible_games,
            COALESCE(MAX(p.peak3_moves), COUNT(*)) AS peak3_moves
        FROM enriched_moves m
        LEFT JOIN peak_games p
            ON m.player = p.player AND m.cohort = p.cohort AND m.speed = p.speed
        GROUP BY m.player, m.cohort, m.speed
        HAVING COUNT(*) >= {MIN_EVALUATED_MOVES}
    ),
    z_scored AS (
        SELECT
            *,
            -- cap effective sample size at 120 moves so Z-scores stay comparable across players
            ROUND((exp_capped_cp_loss - avg_capped_cp_loss) / NULLIF(exp_capped_cp_loss_std / SQRT(LEAST(moves_analyzed, 120)), 0), 2) AS z_accuracy_cp,
            ROUND(((top1_pct / 100.0) - exp_top1) / NULLIF(exp_top1_std / SQRT(LEAST(moves_analyzed, 120)), 0), 2) AS z_top1_match,
            -- burst detection: best 3 games accuracy vs expected baseline (order-statistic bias adjusted)
            ROUND(
                ((exp_capped_cp_loss - peak3_cp_loss) / NULLIF(exp_capped_cp_loss_std / SQRT(LEAST(peak3_moves, 60.0)), 0))
- CASE
                    WHEN eligible_games > peak3_games AND peak3_games > 0
                    THEN SQRT(peak3_games) * 1.05 * SQRT(LN(eligible_games * 1.0 / peak3_games))
- ((eligible_games - peak3_games) * 1.0 / (eligible_games - peak3_games + 0.5))
                    ELSE 0.0
                END,
                2
            ) AS z_peak_cp,
            ROUND(
                (((peak3_top1_pct / 100.0) - exp_top1) / NULLIF(exp_top1_std / SQRT(LEAST(peak3_moves, 60.0)), 0))
- CASE
                    WHEN eligible_games > peak3_games AND peak3_games > 0
                    THEN SQRT(peak3_games) * 1.05 * SQRT(LN(eligible_games * 1.0 / peak3_games))
- ((eligible_games - peak3_games) * 1.0 / (eligible_games - peak3_games + 0.5))
                    ELSE 0.0
                END,
                2
            ) AS z_peak_top1,
            -- speed- and Elo-calibrated pacing anomaly (0 to 10 scale)
            ROUND(GREATEST(0.0, LEAST(10.0,
                ((exp_time_cv - COALESCE(time_cv, exp_time_cv)) / NULLIF(GREATEST(exp_time_cv_std, 0.15), 0)) * 3.0
            )), 2) AS robotic_pacing_score
        FROM player_stats
    ),
    scored AS (
        SELECT
            *,
            ROUND(LEAST(100.0, GREATEST(0.0,
                -- 1. overall accuracy & top-1 engine match (up to ~45 pts)
                (GREATEST(0, COALESCE(z_accuracy_cp, 0)) * 4.5) +
                (GREATEST(0, COALESCE(z_top1_match, 0)) * 4.5) +
                -- 2. selective burst accuracy across top-3 games (up to ~35 pts)
                (GREATEST(0, COALESCE(z_peak_cp, 0)) * 2.5) +
                (GREATEST(0, COALESCE(z_peak_top1, 0)) * 2.5) +
                -- 3. critical middle-game precision bonus (up to ~15 pts)
                (GREATEST(0, COALESCE(critical_top1_pct, top1_pct) - (COALESCE(exp_top1, 0) * 100)) * 0.9) +
                -- 4. robotic pacing amplifies risk ONLY when accuracy is already above baseline
                (CASE
                    WHEN COALESCE(z_accuracy_cp, 0) > 0.5 OR COALESCE(z_peak_cp, 0) > 1.0
                    THEN robotic_pacing_score * 2.0
                    ELSE robotic_pacing_score * 0.4
                END)
            )), 1) AS fraud_risk_score
        FROM z_scored
    )
    SELECT
        player,
        cohort,
        speed,
        max_elo,
        primary_bracket,
        games_analyzed,
        moves_analyzed,
        avg_cp_loss,
        ROUND(exp_cp_loss, 2) AS baseline_cp_loss,
        ROUND(peak3_cp_loss, 2) AS peak3_cp_loss,
        top1_pct,
        ROUND(exp_top1 * 100, 2) AS baseline_top1_pct,
        ROUND(peak3_top1_pct, 2) AS peak3_top1_pct,
        critical_top1_pct,
        avg_move_time,
        time_cv,
        z_accuracy_cp,
        z_top1_match,
        robotic_pacing_score,
        fraud_risk_score,
        CASE
            WHEN fraud_risk_score >= 75 THEN 'HIGH_RISK'
            WHEN fraud_risk_score >= 50 THEN 'MODERATE_SUSPICION'
            ELSE 'NORMAL'
        END AS risk_tier
    FROM scored
    ORDER BY fraud_risk_score DESC;
    """

    ranking_df = con.execute(ranking_query).df()
    ranking_df.to_csv(OUT_RANKING_CSV, index=False)

    print(f"[OK] Risk scoring complete. Saved {len(ranking_df)} player profiles to {OUT_RANKING_CSV}\n")
    cols_to_show = [
        "player", "cohort", "speed", "max_elo", "avg_cp_loss",
        "baseline_cp_loss", "top1_pct", "time_cv", "fraud_risk_score", "risk_tier"
    ]
    print(ranking_df[cols_to_show].head(20).to_string(index=False))

    suspects_df = ranking_df[ranking_df["cohort"] == "suspect_0"]
    if not suspects_df.empty:
        print(f"\n[*] Active suspect_0 cohort evaluated ({len(suspects_df)} profiles):")
        print(suspects_df[cols_to_show].to_string(index=False))

    # compute explicit false positive / false negative rates per cohort via DuckDB
    con.register("scored_ranking", ranking_df)
    validation_query = """
    WITH cohort_totals AS (
        SELECT
            cohort,
            COUNT(*) AS total_profiles,
            SUM(CASE WHEN risk_tier != 'NORMAL' THEN 1 ELSE 0 END) AS flagged_profiles,
            SUM(CASE WHEN risk_tier = 'MODERATE_SUSPICION' THEN 1 ELSE 0 END) AS moderate_count,
            SUM(CASE WHEN risk_tier = 'HIGH_RISK' THEN 1 ELSE 0 END) AS high_risk_count,
            SUM(CASE WHEN risk_tier = 'NORMAL' THEN 1 ELSE 0 END) AS normal_count
        FROM scored_ranking
        GROUP BY cohort
    )
    SELECT
        cohort,
        total_profiles,
        flagged_profiles,
        moderate_count,
        high_risk_count,
        normal_count,
        ROUND(flagged_profiles * 100.0 / NULLIF(total_profiles, 0), 1) AS non_normal_pct,
        ROUND(high_risk_count * 100.0 / NULLIF(total_profiles, 0), 1) AS high_risk_pct
    FROM cohort_totals
    ORDER BY cohort;
    """

    val_df = con.execute(validation_query).df()
    print("\n[*] Cohort tier breakdown & error rates:")
    print(val_df.to_string(index=False))

    ctrl = val_df[val_df["cohort"] == "control_0"]
    if not ctrl.empty:
        fpr_any = float(ctrl["non_normal_pct"].iloc[0])
        fpr_high = float(ctrl["high_risk_pct"].iloc[0])
        print(f"    -> False Positive Rate (control_0 flagged != NORMAL): {fpr_any:.1f}% (HIGH_RISK only: {fpr_high:.1f}%)")

    cht = val_df[val_df["cohort"] == "cheater_1"]
    if not cht.empty:
        total_c = int(cht["total_profiles"].iloc[0])
        norm_c = int(cht["normal_count"].iloc[0])
        fnr = (norm_c * 100.0 / total_c) if total_c else 0.0
        print(f"    -> False Negative Rate (cheater_1 in NORMAL): {fnr:.1f}% ({norm_c}/{total_c})")


if __name__ == "__main__":
    compute_risk_scores()