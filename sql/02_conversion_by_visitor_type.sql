-- Q2: Do new or returning visitors convert better, and where do most buyers come from?
SELECT
    VisitorType,
    COUNT(*)                                                    AS sessions,
    COUNT_IF(Revenue)::BIGINT                                   AS buyers,   -- COUNT_IF returns HUGEINT
    ROUND(100.0 * AVG(CAST(Revenue AS INTEGER)), 2)             AS conversion_rate_pct,
    -- Share of all buyers in the data set that this group delivers
    ROUND(100.0 * COUNT_IF(Revenue)
          / SUM(COUNT_IF(Revenue)) OVER (), 2)                  AS share_of_buyers_pct
FROM sessions
GROUP BY VisitorType
ORDER BY sessions DESC;
