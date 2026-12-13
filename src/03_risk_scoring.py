import json
import os
import sys
from pathlib import Path
import duckdb
import pandas as pd

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from chess_fairplay.config import (
    BASELINE_JSON as _BASELINE_JSON,
    CLASSIFIER_EVAL_JSON as _CLASSIFIER_EVAL_JSON,
    MIN_EVALUATED_MOVES,
    MOVES_PARQUET as _MOVES_PARQUET,
    RANKING_CSV as _RANKING_CSV,
    SCORED_PARQUET as _SCORED_PARQUET,
)
from chess_fairplay.scoring import (
    enrich_moves_with_baseline,
    fit_and_evaluate_classifier,
    load_baseline_df,
    score_profiles_cross_sectional,
)

MOVES_PARQUET = str(_MOVES_PARQUET)
BASELINE_JSON = str(_BASELINE_JSON)
OUT_RANKING_CSV = str(_RANKING_CSV)
OUT_SCORED_PARQUET = str(_SCORED_PARQUET)
OUT_EVAL_JSON = str(_CLASSIFIER_EVAL_JSON)


def compute_risk_scores():
    """Enrich moves against baseline, compute cross-sectional heuristic scores, and fit CV classifier."""
    if not os.path.exists(MOVES_PARQUET):
        print(f"[!] {MOVES_PARQUET} not found. Run 02_extract_features.py first.")
        return

    os.makedirs(os.path.dirname(os.path.abspath(OUT_RANKING_CSV)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(OUT_SCORED_PARQUET)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(OUT_EVAL_JSON)), exist_ok=True)

    moves_df = pd.read_parquet(MOVES_PARQUET)
    baseline_df = load_baseline_df(BASELINE_JSON)

    enriched_df = enrich_moves_with_baseline(moves_df, baseline_df)
    enriched_df.to_parquet(OUT_SCORED_PARQUET, index=False)

    ranking_df, _ = score_profiles_cross_sectional(
        enriched_df,
        min_evaluated_moves=MIN_EVALUATED_MOVES,
    )
    if ranking_df.empty:
        print(f"[!] No player profiles reached the minimum of {MIN_EVALUATED_MOVES} scorable moves.")
        return

    ranking_df, eval_report = fit_and_evaluate_classifier(ranking_df, n_splits=5)
    ranking_df.to_csv(OUT_RANKING_CSV, index=False)

    with open(OUT_EVAL_JSON, "w", encoding="utf-8") as f:
        json.dump(eval_report, f, indent=2)

    print(f"[OK] Risk scoring complete. Saved {len(ranking_df)} player profiles to {OUT_RANKING_CSV}\n")
    cols_to_show = [
        "player", "cohort", "speed", "max_elo", "avg_wp_loss", "avg_cp_loss",
        "top1_pct", "time_cv", "fraud_risk_score", "ml_risk_score", "risk_tier",
    ]
    print(ranking_df[cols_to_show].head(20).to_string(index=False))

    # Cohort tier breakdown & error rates via DuckDB
    con = duckdb.connect(database=":memory:")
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
    con.close()

    print("\n[*] Cohort tier breakdown & heuristic error rates:")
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

    if eval_report.get("status") == "OK":
        hb = eval_report["heuristic_baseline"]
        print(f"\n[*] Player-Grouped Cross-Validation ({eval_report['cv_strategy']}):")
        print(f"    Heuristic Score          -> ROC-AUC: {hb['roc_auc']:.4f} | PR-AUC: {hb['pr_auc']:.4f} | Brier: {hb['brier_score']:.4f}")
        for m_name, m_stats in eval_report["models"].items():
            sel = " [SELECTED]" if m_name == eval_report["selected_model"] else ""
            print(
                f"    {m_name:<24s} -> OOF ROC-AUC: {m_stats['oof_roc_auc']:.4f} | "
                f"OOF PR-AUC: {m_stats['oof_pr_auc']:.4f} | Brier: {m_stats['oof_brier_score']:.4f}{sel}"
            )
        print(f"    Saved classifier evaluation -> {OUT_EVAL_JSON}")


if __name__ == "__main__":
    compute_risk_scores()
