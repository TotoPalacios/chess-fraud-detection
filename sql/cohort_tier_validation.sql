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
