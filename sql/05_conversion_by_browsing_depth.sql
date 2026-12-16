-- Q5: Does browsing depth (number of product pages viewed) predict conversion?
-- Bands are chosen for readability, not optimised.
SELECT
    CASE
        WHEN ProductRelated = 0               THEN '0'
        WHEN ProductRelated BETWEEN 1 AND 5   THEN '1-5'
        WHEN ProductRelated BETWEEN 6 AND 20  THEN '6-20'
        WHEN ProductRelated BETWEEN 21 AND 50 THEN '21-50'
        ELSE '51+'
    END                                                AS product_pages,
    COUNT(*)                                           AS sessions,
    COUNT_IF(Revenue)::BIGINT                          AS buyers,   -- COUNT_IF returns HUGEINT
    ROUND(100.0 * AVG(CAST(Revenue AS INTEGER)), 2)    AS conversion_rate_pct,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS share_of_sessions_pct
FROM sessions
GROUP BY product_pages
ORDER BY MIN(ProductRelated);
