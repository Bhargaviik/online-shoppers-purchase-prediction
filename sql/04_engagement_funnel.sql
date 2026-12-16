-- Q4: Where do sessions drop out of the funnel?
-- Nested stages: every stage is a subset of the one before it.
--   1 all sessions
--   2 viewed at least one product page
--   3 ... and visited a page with a value (PageValues > 0)
--   4 ... and purchased
-- Row 5 counts ALL buyers, to show how many buy without passing stage 3.
WITH flags AS (
    SELECT
        ProductRelated > 0                        AS s2,
        ProductRelated > 0 AND PageValues > 0     AS s3,
        Revenue                                   AS bought
    FROM sessions
),
stages AS (
    SELECT 1 AS step, '1 all sessions'               AS stage, COUNT(*)                                 AS sessions FROM flags
    UNION ALL
    SELECT 2, '2 viewed a product page',                       COUNT(*) FILTER (WHERE s2)                          FROM flags
    UNION ALL
    SELECT 3, '3 reached a valued page',                       COUNT(*) FILTER (WHERE s3)                          FROM flags
    UNION ALL
    SELECT 4, '4 purchased (via stage 3)',                     COUNT(*) FILTER (WHERE s3 AND bought)               FROM flags
    UNION ALL
    SELECT 5, '5 purchased (any path)',                        COUNT(*) FILTER (WHERE bought)                      FROM flags
)
SELECT
    stage,
    sessions,
    ROUND(100.0 * sessions / FIRST_VALUE(sessions) OVER (ORDER BY step), 2)  AS pct_of_all,
    -- Step-to-step conversion; not meaningful for row 5, which is not nested
    CASE WHEN step <= 4
         THEN ROUND(100.0 * sessions / LAG(sessions) OVER (ORDER BY step), 2)
    END                                                                       AS pct_of_previous_stage
FROM stages
ORDER BY step;
