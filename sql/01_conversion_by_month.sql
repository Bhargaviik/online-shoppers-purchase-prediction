-- Q1: How do traffic volume and conversion rate change across months?
-- Table `sessions` is a DuckDB in-memory table loaded from the raw CSV (see src/sql_utils.py).
-- Raw labels are kept as they are: 'June' is spelled out, Jan and Apr do not occur.
SELECT
    Month,
    COUNT(*)                                             AS sessions,
    COUNT_IF(Revenue)::BIGINT                            AS buyers,   -- COUNT_IF returns HUGEINT
    ROUND(100.0 * AVG(CAST(Revenue AS INTEGER)), 2)      AS conversion_rate_pct,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)   AS share_of_sessions_pct
FROM sessions
GROUP BY Month
-- Sort in calendar order (sorting only, the labels are not changed)
ORDER BY list_position(['Jan','Feb','Mar','Apr','May','June','Jul','Aug','Sep','Oct','Nov','Dec'], Month);
