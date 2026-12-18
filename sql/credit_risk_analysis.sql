-- =============================================================================
-- CardShield SQL Analytics — Credit Default Risk (UCI 350, Schema: credit)
-- =============================================================================
-- 12 Business Queries (C01 - C12)
--
-- Important Methodological Reminders:
--   * Dataset B is completely independent from Dataset A (IEEE-CIS).
--   * Undocumented codes (-2, 0 in PAY_*; 0, 5, 6 in EDUCATION; 0 in MARRIAGE)
--     are preserved explicitly so data anomalies are audited transparently.
--   * Demographic slices are for exploratory risk & fairness auditing ONLY —
--     NOT proof of causation or approved lending criteria.
-- =============================================================================


-- @query: C01 | Overall Credit Portfolio Default Rate and Exposure
-- Business Question: What is the overall default rate and total credit limit exposure?
-- Techniques: Aggregate functions, conditional aggregation (FILTER WHERE), NULLIF
-- Explanation: Establishes portfolio baseline for client-count default rate and limit-weighted default exposure.
-- Result Interpretation: Compare count-based default rate vs. limit-weighted default rate.
--   If limit-weighted rate < count rate, defaults cluster more heavily among lower-limit accounts.
-- Business Implication: Frames expected-loss context (default rate alone ignores exposure-at-default magnitude).
SELECT
    COUNT(*)                                                                AS total_clients,
    COUNT(*) FILTER (WHERE default_next_month = 1)                          AS defaulted_clients,
    COUNT(*) FILTER (WHERE default_next_month = 0)                          AS non_defaulted_clients,
    ROUND(100.0 * AVG(default_next_month), 4)                               AS default_rate_pct,
    ROUND(SUM(limit_bal), 2)                                                AS total_credit_limit_ntd,
    ROUND(SUM(limit_bal) FILTER (WHERE default_next_month = 1), 2)          AS defaulted_limit_ntd,
    ROUND(
        100.0 * SUM(limit_bal) FILTER (WHERE default_next_month = 1)
        / NULLIF(SUM(limit_bal), 0),
        4
    )                                                                       AS limit_weighted_default_pct
FROM credit.clients;


-- @query: C02 | Default Rate by Latest Repayment Status (pay_0, Sep 2005)
-- Business Question: How does default rate vary across repayment-history statuses?
-- Techniques: GROUP BY, CASE WHEN code mapping, subquery baseline ratio
-- Explanation: Separates documented codes (-1 pay duly, 1..9 months delayed) from undocumented codes (-2, 0).
-- Result Interpretation: Observe whether default rate climbs sharply once delay >= 1 or >= 2 months.
-- Business Implication: Repayment delinquency status is a primary early-warning signal for collections outreach.
SELECT
    pay_0,
    CASE
        WHEN pay_0 = -2 THEN 'Undocumented (-2: often no consumption)'
        WHEN pay_0 = -1 THEN 'Pay Duly (-1)'
        WHEN pay_0 = 0  THEN 'Undocumented (0: often revolving credit)'
        WHEN pay_0 = 1  THEN 'Delay 1 Month'
        WHEN pay_0 = 2  THEN 'Delay 2 Months'
        WHEN pay_0 >= 3 THEN 'Delay 3+ Months'
        ELSE 'Other'
    END                                                                     AS status_label,
    COUNT(*)                                                                AS client_count,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)                      AS share_of_clients_pct,
    COUNT(*) FILTER (WHERE default_next_month = 1)                          AS default_count,
    ROUND(100.0 * AVG(default_next_month), 4)                               AS default_rate_pct,
    ROUND(
        AVG(default_next_month) / NULLIF((SELECT AVG(default_next_month) FROM credit.clients), 0),
        2
    )                                                                       AS risk_ratio_vs_baseline
FROM credit.clients
GROUP BY pay_0, 2
ORDER BY pay_0;


-- @query: C03 | Default Risk Across Credit Limit Quintiles
-- Business Question: How does default risk vary across credit limit tiers?
-- Techniques: CTE, NTILE(5) window function, aggregates
-- Explanation: Splits the 30,000-client portfolio into 5 equal-size credit limit quintiles (Q1 lowest, Q5 highest).
-- Result Interpretation: Inspect monotonic drop or jump in default_rate_pct and average bill_amt1 across tiers.
-- Business Implication: Helps risk teams monitor whether limit-setting policy aligns with observed repayment risk.
WITH limit_quintiles AS (
    SELECT
        client_id,
        limit_bal,
        bill_amt1,
        default_next_month,
        NTILE(5) OVER (ORDER BY limit_bal ASC, client_id ASC)               AS limit_quintile
    FROM credit.clients
)
SELECT
    limit_quintile,
    COUNT(*)                                                                AS client_count,
    ROUND(MIN(limit_bal), 0)                                                AS min_limit_ntd,
    ROUND(MAX(limit_bal), 0)                                                AS max_limit_ntd,
    ROUND(AVG(bill_amt1), 2)                                                AS avg_latest_bill_ntd,
    COUNT(*) FILTER (WHERE default_next_month = 1)                          AS default_count,
    ROUND(100.0 * AVG(default_next_month), 4)                               AS default_rate_pct
FROM limit_quintiles
GROUP BY limit_quintile
ORDER BY limit_quintile;


-- @query: C04 | Latest Bill-to-Limit Ratio (Credit Utilization Proxy) vs. Default
-- Business Question: Do clients with high bill-to-limit utilization default more often?
-- Techniques: CTE, CASE WHEN, NULLIF zero-division guard
-- Explanation: Computes latest utilization ratio = bill_amt1 / NULLIF(limit_bal, 0) and separates negative/zero bills.
-- Result Interpretation: Look for elevated default rates once utilization exceeds 80%-100% (over-limit).
-- Business Implication: High utilization is a classic liquidity-stress feature for credit-risk scoring and alerts.
WITH util AS (
    SELECT
        client_id,
        default_next_month,
        bill_amt1 / NULLIF(limit_bal, 0)                                    AS util_ratio
    FROM credit.clients
)
SELECT
    CASE
        WHEN util_ratio < 0     THEN '1. Negative Bill (< 0%)'
        WHEN util_ratio = 0     THEN '2. Zero Bill (0%)'
        WHEN util_ratio < 0.30  THEN '3. Low (0-30%)'
        WHEN util_ratio < 0.60  THEN '4. Moderate (30-60%)'
        WHEN util_ratio < 0.90  THEN '5. High (60-90%)'
        WHEN util_ratio <= 1.00 THEN '6. Near/At Limit (90-100%)'
        ELSE '7. Over Limit (> 100%)'
    END                                                                     AS utilization_band,
    COUNT(*)                                                                AS client_count,
    COUNT(*) FILTER (WHERE default_next_month = 1)                          AS default_count,
    ROUND(100.0 * AVG(default_next_month), 4)                               AS default_rate_pct
FROM util
GROUP BY 1
ORDER BY 1;


-- @query: C05 | Payment-to-Previous-Bill Coverage Ratio vs. Default
-- Business Question: How does the ratio of payment to prior statement bill relate to next-month default?
-- Techniques: CTE, CASE WHEN, NULLIF guard
-- Explanation: Compares Sep 2005 payment (pay_amt1) against Aug 2005 bill (bill_amt2) to measure repayment coverage.
-- Result Interpretation: Low coverage ratios (<10%) typically signal minimum-payment-only or distressed behavior.
-- Business Implication: Identifies revolving borrowers who may benefit from structured repayment reminders.
WITH coverage AS (
    SELECT
        client_id,
        default_next_month,
        bill_amt2,
        pay_amt1,
        CASE
            WHEN bill_amt2 <= 0 THEN NULL
            ELSE pay_amt1 / NULLIF(bill_amt2, 0)
        END                                                                 AS pay_to_prev_bill_ratio
    FROM credit.clients
)
SELECT
    CASE
        WHEN bill_amt2 <= 0                  THEN '0. Zero/Credit Prior Bill'
        WHEN pay_amt1 = 0                    THEN '1. No Payment (0%)'
        WHEN pay_to_prev_bill_ratio < 0.10   THEN '2. < 10% Paid'
        WHEN pay_to_prev_bill_ratio < 0.50   THEN '3. 10% - 49% Paid'
        WHEN pay_to_prev_bill_ratio < 0.99   THEN '4. 50% - 98% Paid'
        ELSE '5. Paid in Full (>= 99%)'
    END                                                                     AS payment_coverage_band,
    COUNT(*)                                                                AS client_count,
    COUNT(*) FILTER (WHERE default_next_month = 1)                          AS default_count,
    ROUND(100.0 * AVG(default_next_month), 4)                               AS default_rate_pct
FROM coverage
GROUP BY 1
ORDER BY 1;


-- @query: C06 | Monthly Delinquency Trend Across Apr-Sep 2005 (Date Functions + LAG)
-- Business Question: How did the share of delayed accounts change month over month across the 6-month window?
-- Techniques: INNER JOIN, DATE_TRUNC, EXTRACT, TO_CHAR, LAG()
-- Explanation: Uses the normalized credit.monthly_statements table with real DATE values (2005-04-01..2005-09-01).
-- Result Interpretation: Inspect month-over-month delinquency shifts (pay_status >= 1 and >= 2) and average bill.
-- Business Implication: Tracks portfolio-level credit deterioration over time before defaults materialize.
WITH monthly AS (
    SELECT
        DATE_TRUNC('month', m.statement_month)::DATE                        AS month_start,
        EXTRACT(YEAR FROM m.statement_month)::INT                           AS stmt_year,
        EXTRACT(MONTH FROM m.statement_month)::INT                          AS stmt_month,
        COUNT(*)                                                            AS active_records,
        ROUND(100.0 * AVG(CASE WHEN m.pay_status >= 1 THEN 1.0 ELSE 0.0 END), 2) AS delayed_1plus_pct,
        ROUND(100.0 * AVG(CASE WHEN m.pay_status >= 2 THEN 1.0 ELSE 0.0 END), 2) AS delayed_2plus_pct,
        ROUND(AVG(m.bill_amt), 2)                                           AS avg_bill_amt,
        ROUND(AVG(m.pay_amt), 2)                                            AS avg_pay_amt
    FROM credit.monthly_statements AS m
    INNER JOIN credit.clients AS c
        ON m.client_id = c.client_id
    GROUP BY 1, 2, 3
)
SELECT
    TO_CHAR(month_start, 'YYYY-MM')                                         AS statement_month,
    active_records,
    delayed_1plus_pct,
    ROUND(delayed_1plus_pct - LAG(delayed_1plus_pct) OVER (ORDER BY month_start), 2)
                                                                            AS mom_change_1plus_pp,
    delayed_2plus_pct,
    avg_bill_amt,
    avg_pay_amt
FROM monthly
ORDER BY month_start;


-- @query: C07 | Repayment Status Trajectory (Improving vs. Deteriorating)
-- Business Question: Are clients whose repayment status worsened in the latest month more likely to default?
-- Techniques: CTE, LAG() and LEAD() on normalized time series, INNER JOIN
-- Explanation: Compares each client's Sep 2005 status (month_index=1) against Aug 2005 (month_index=2).
--   Ordering by statement_month ASC makes LAG() = previous month and LEAD() = next observed month.
-- Result Interpretation: Compare default rates for 'Worsened' vs. 'Stable' vs. 'Improved' repayment status.
-- Business Implication: Trajectory features capture momentum beyond static snapshot scores.
WITH transitions AS (
    SELECT
        client_id,
        statement_month,
        pay_status,
        LAG(pay_status) OVER (
            PARTITION BY client_id
            ORDER BY statement_month ASC
        )                                                                   AS prev_pay_status,
        LEAD(statement_month) OVER (
            PARTITION BY client_id
            ORDER BY statement_month ASC
        )                                                                   AS next_month_check
    FROM credit.monthly_statements
)
SELECT
    CASE
        WHEN t.pay_status > t.prev_pay_status THEN 'Worsened (Higher Delay)'
        WHEN t.pay_status < t.prev_pay_status THEN 'Improved (Lower Delay)'
        ELSE 'Unchanged'
    END                                                                     AS sep_trajectory,
    COUNT(*)                                                                AS client_count,
    COUNT(*) FILTER (WHERE c.default_next_month = 1)                        AS default_count,
    ROUND(100.0 * AVG(c.default_next_month), 4)                             AS default_rate_pct
FROM transitions AS t
INNER JOIN credit.clients AS c
    ON t.client_id = c.client_id
WHERE t.statement_month = DATE '2005-09-01'
  AND t.prev_pay_status IS NOT NULL
  AND t.next_month_check IS NULL
GROUP BY 1
ORDER BY default_rate_pct DESC;


-- @query: C08 | Chronic Delinquency Count Across 6 Months (Apr-Sep 2005)
-- Business Question: How sharply does default risk rise with the number of delayed months?
-- Techniques: CTE, conditional aggregation, GROUP BY
-- Explanation: Counts how many of the 6 observed months had pay_status >= 1 and >= 2 per client.
-- Result Interpretation: Tests dose-response relationship between repeat delinquency and next-month default.
-- Business Implication: Validates count-of-delinquent-months as a transparent, explainable risk feature.
WITH client_delinquency AS (
    SELECT
        client_id,
        COUNT(*) FILTER (WHERE pay_status >= 1)                             AS months_delayed_1plus,
        COUNT(*) FILTER (WHERE pay_status >= 2)                             AS months_delayed_2plus
    FROM credit.monthly_statements
    GROUP BY client_id
)
SELECT
    d.months_delayed_1plus,
    COUNT(*)                                                                AS client_count,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)                      AS share_of_portfolio_pct,
    COUNT(*) FILTER (WHERE c.default_next_month = 1)                        AS default_count,
    ROUND(100.0 * AVG(c.default_next_month), 4)                             AS default_rate_pct,
    ROUND(AVG(d.months_delayed_2plus), 2)                                   AS avg_months_2plus
FROM client_delinquency AS d
INNER JOIN credit.clients AS c
    ON d.client_id = c.client_id
GROUP BY d.months_delayed_1plus
ORDER BY d.months_delayed_1plus;


-- @query: C09 | Age Bracket x Credit Limit Tier Default Matrix
-- Business Question: Which age-group and credit-limit segments carry the highest default rates?
-- Techniques: CASE WHEN, GROUP BY, HAVING, RANK() window
-- Explanation: Cross-tabulates age brackets against low/mid/high credit limit tiers (minimum 200 clients).
-- Result Interpretation: Distinguishes thin-file younger low-limit risk from high-limit portfolio risk.
-- Business Implication: Informs targeted underwriting review (remembering demographic fairness governance).
SELECT
    CASE
        WHEN age < 25  THEN '1. 18-24'
        WHEN age < 35  THEN '2. 25-34'
        WHEN age < 45  THEN '3. 35-44'
        WHEN age < 55  THEN '4. 45-54'
        ELSE '5. 55+'
    END                                                                     AS age_bracket,
    CASE
        WHEN limit_bal < 50000  THEN 'Low (< 50k)'
        WHEN limit_bal < 200000 THEN 'Mid (50k-199k)'
        ELSE 'High (>= 200k)'
    END                                                                     AS limit_tier,
    COUNT(*)                                                                AS client_count,
    ROUND(100.0 * AVG(default_next_month), 4)                               AS default_rate_pct,
    RANK() OVER (ORDER BY AVG(default_next_month) DESC)                     AS risk_rank
FROM credit.clients
GROUP BY 1, 2
HAVING COUNT(*) >= 200
ORDER BY risk_rank;


-- @query: C10 | Demographic Code Audit and Exploratory Fairness Slice
-- Business Question: How are demographic categories coded (incl. undocumented codes), and do default rates differ?
-- Techniques: UNION ALL, GROUP BY, conditional aggregation
-- Explanation: Audits sex, education, and marriage distributions explicitly including undocumented codes (0, 5, 6).
--   IMPORTANT: Use strictly for data-quality auditing and exploratory fairness diagnostics — NOT for lending decisions.
-- Result Interpretation: Flag small/undocumented groups and check observed base-rate disparities.
-- Business Implication: Supports responsible AI documentation and Phase 7 fairness subgroup evaluation.
SELECT
    'EDUCATION'                                                             AS attribute,
    education_raw::TEXT || ' (' || education_label || ')'                   AS category,
    COUNT(*)                                                                AS client_count,
    ROUND(100.0 * AVG(default_next_month), 4)                               AS default_rate_pct
FROM credit.clients
GROUP BY education_raw, education_label
UNION ALL
SELECT
    'MARRIAGE',
    marriage_raw::TEXT || ' (' || marriage_label || ')',
    COUNT(*),
    ROUND(100.0 * AVG(default_next_month), 4)
FROM credit.clients
GROUP BY marriage_raw, marriage_label
UNION ALL
SELECT
    'SEX',
    sex_raw::TEXT || ' (' || sex_label || ')',
    COUNT(*),
    ROUND(100.0 * AVG(default_next_month), 4)
FROM credit.clients
GROUP BY sex_raw, sex_label
ORDER BY attribute, category;


-- @query: C11 | Top 3 Highest-Exposure Defaulted Clients per Limit Tier
-- Business Question: What are the largest single-account exposures among defaulted accounts in each limit tier?
-- Techniques: CTE, ROW_NUMBER() PARTITION BY
-- Explanation: Surfaces top-exposure defaults for case-level underwriting review.
-- Result Interpretation: Inspect whether these accounts showed earlier pay_2/pay_3 warning signs before defaulting.
-- Business Implication: Prioritizes loss-given-default review for large-exposure accounts.
WITH ranked_defaults AS (
    SELECT
        client_id,
        CASE
            WHEN limit_bal < 50000  THEN 'Low (< 50k)'
            WHEN limit_bal < 200000 THEN 'Mid (50k-199k)'
            ELSE 'High (>= 200k)'
        END                                                                 AS limit_tier,
        limit_bal,
        bill_amt1,
        pay_0,
        pay_2,
        pay_3,
        ROW_NUMBER() OVER (
            PARTITION BY
                CASE
                    WHEN limit_bal < 50000  THEN 'Low (< 50k)'
                    WHEN limit_bal < 200000 THEN 'Mid (50k-199k)'
                    ELSE 'High (>= 200k)'
                END
            ORDER BY bill_amt1 DESC, client_id ASC
        )                                                                   AS rn
    FROM credit.clients
    WHERE default_next_month = 1
)
SELECT
    limit_tier,
    rn,
    client_id,
    limit_bal,
    bill_amt1,
    pay_0,
    pay_2,
    pay_3
FROM ranked_defaults
WHERE rn <= 3
ORDER BY limit_tier, rn;


-- @query: C12 | 6-Month Bill Growth and Average Payment Coverage Summary
-- Business Question: Do accounts with growing balances relative to payments default at higher rates?
-- Techniques: CTE, LEFT JOIN to aggregated normalized table, CASE WHEN
-- Explanation: Joins credit.clients to 6-month aggregates from credit.monthly_statements to compare bill growth
--   (Sep 2005 minus Apr 2005) and total payments / total bills across defaulted vs. non-defaulted accounts.
-- Result Interpretation: Compare median/mean bill growth and total payment coverage ratio between classes.
-- Business Implication: Supports engineered balance-trend and repayment-velocity features in Phase 4.
WITH stmt_summary AS (
    SELECT
        client_id,
        SUM(bill_amt)                                                       AS total_bill_6m,
        SUM(pay_amt)                                                        AS total_pay_6m,
        MAX(pay_status)                                                     AS worst_pay_status_6m
    FROM credit.monthly_statements
    GROUP BY client_id
)
SELECT
    CASE WHEN c.default_next_month = 1 THEN 'Default' ELSE 'Non-Default' END AS outcome_class,
    COUNT(*)                                                                AS client_count,
    ROUND(AVG(c.bill_amt1 - c.bill_amt6), 2)                                AS avg_bill_change_sep_vs_apr,
    ROUND(
        AVG(
            CASE
                WHEN s.total_bill_6m > 0 THEN s.total_pay_6m / s.total_bill_6m
                ELSE NULL
            END
        ),
        4
    )                                                                       AS avg_6m_pay_to_bill_ratio,
    ROUND(AVG(s.worst_pay_status_6m), 2)                                    AS avg_worst_pay_status_6m,
    ROUND(AVG(c.limit_bal), 2)                                              AS avg_limit_bal_ntd
FROM credit.clients AS c
LEFT JOIN stmt_summary AS s
    ON c.client_id = s.client_id
GROUP BY c.default_next_month
ORDER BY c.default_next_month;
