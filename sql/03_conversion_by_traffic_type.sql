-- Q3: Which traffic sources (integer codes, labels not published) bring buyers?
-- Groups under 100 sessions are flagged: their conversion rates are too noisy to act on.
SELECT
    TrafficType,
    COUNT(*)                                                    AS sessions,
    COUNT_IF(Revenue)::BIGINT                                   AS buyers,   -- COUNT_IF returns HUGEINT
    ROUND(100.0 * AVG(CAST(Revenue AS INTEGER)), 2)             AS conversion_rate_pct,
    ROUND(100.0 * COUNT_IF(Revenue)
          / SUM(COUNT_IF(Revenue)) OVER (), 2)                  AS share_of_buyers_pct,
    COUNT(*) < 100                                              AS small_sample
FROM sessions
GROUP BY TrafficType
ORDER BY sessions DESC;
