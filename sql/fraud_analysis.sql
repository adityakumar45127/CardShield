-- =============================================================================
-- CardShield SQL Analytics — Fraud Detection (IEEE-CIS, Schema: fraud)
-- =============================================================================
-- 16 Business Queries (F01 - F16)
--
-- Important Schema Reminders:
--   * IEEE-CIS has NO verified unique customer_id. Entity proxies (e.g., card1
--     + addr1) are explicitly labeled as proxies, never claimed as unique users.
--   * transaction_dt is relative seconds from an undisclosed origin, NOT a
--     real-world calendar timestamp.
--   * All queries use the labeled training partition only.
-- =============================================================================


-- @query: F01 | Overall Fraud Prevalence and Dollar Exposure
-- Business Question: What is the overall fraud rate and total transaction dollar exposure?
-- Techniques: Aggregate functions, conditional aggregation (FILTER WHERE), NULLIF
-- Explanation: Establishes the portfolio baseline for class imbalance and dollar-weighted risk.
-- Result Interpretation: Compare transaction-count fraud rate against dollar-weighted fraud rate.
--   If dollar fraud rate > count fraud rate, fraudulent transactions tend to carry higher amounts.
-- Business Implication: Informs whether monitoring should optimize pure fraud count or dollar value at risk.
SELECT
    COUNT(*)                                                                AS total_transactions,
    COUNT(*) FILTER (WHERE is_fraud = 1)                                    AS fraud_transactions,
    COUNT(*) FILTER (WHERE is_fraud = 0)                                    AS genuine_transactions,
    ROUND(100.0 * COUNT(*) FILTER (WHERE is_fraud = 1) / NULLIF(COUNT(*), 0), 4)
                                                                            AS fraud_rate_pct,
    ROUND(SUM(transaction_amt), 2)                                          AS total_amount_usd,
    ROUND(SUM(transaction_amt) FILTER (WHERE is_fraud = 1), 2)              AS fraud_amount_usd,
    ROUND(
        100.0 * SUM(transaction_amt) FILTER (WHERE is_fraud = 1)
        / NULLIF(SUM(transaction_amt), 0),
        4
    )                                                                       AS fraud_amount_share_pct
FROM fraud.transactions;


-- @query: F02 | Fraud Rate and Exposure by Product Code
-- Business Question: Which transaction categories (product_cd) carry the highest fraud rate?
-- Techniques: GROUP BY, HAVING, CASE WHEN, conditional aggregation, subquery baseline comparison
-- Explanation: Aggregates volume, fraud rate, average ticket size, and excess risk over portfolio baseline.
-- Result Interpretation: Review fraud_rate_vs_avg_ratio (>1.0 means riskier than overall average).
-- Business Implication: High-risk product codes merit stricter step-up authentication (3DS/OTP) or velocity limits.
SELECT
    COALESCE(product_cd, 'MISSING')                                         AS product_cd,
    COUNT(*)                                                                AS tx_count,
    COUNT(*) FILTER (WHERE is_fraud = 1)                                    AS fraud_count,
    ROUND(100.0 * AVG(is_fraud), 4)                                         AS fraud_rate_pct,
    ROUND(
        AVG(is_fraud) / NULLIF((SELECT AVG(is_fraud) FROM fraud.transactions), 0),
        2
    )                                                                       AS risk_ratio_vs_baseline,
    ROUND(SUM(transaction_amt) FILTER (WHERE is_fraud = 1), 2)              AS fraud_amount_usd,
    ROUND(AVG(transaction_amt), 2)                                          AS avg_tx_amt_usd,
    CASE
        WHEN AVG(is_fraud) >= 0.08 THEN 'High Risk'
        WHEN AVG(is_fraud) >= 0.03 THEN 'Moderate Risk'
        ELSE 'Lower Risk'
    END                                                                     AS risk_tier
FROM fraud.transactions
GROUP BY COALESCE(product_cd, 'MISSING')
HAVING COUNT(*) >= 100
ORDER BY fraud_rate_pct DESC;


-- @query: F03 | Hourly Fraud Pattern (Relative Clock Hour)
-- Business Question: How does fraud vary across relative hours of the day (0-23)?
-- Techniques: Derived time bucket, GROUP BY, conditional aggregation, RANK() window
-- Explanation: Uses transaction_hour derived from FLOOR((transaction_dt % 86400) / 3600).
--   Note: Hour 0 is relative to the hidden origin timestamp, NOT necessarily midnight local time.
-- Result Interpretation: Identify peak fraud-rate hours and compare against peak volume hours.
-- Business Implication: Enables dynamic, hour-aware alert thresholds without hurting daytime conversion.
SELECT
    transaction_hour,
    COUNT(*)                                                                AS tx_count,
    COUNT(*) FILTER (WHERE is_fraud = 1)                                    AS fraud_count,
    ROUND(100.0 * AVG(is_fraud), 4)                                         AS fraud_rate_pct,
    ROUND(SUM(transaction_amt) FILTER (WHERE is_fraud = 1), 2)              AS fraud_amount_usd,
    RANK() OVER (ORDER BY AVG(is_fraud) DESC)                               AS fraud_rate_rank
FROM fraud.transactions
GROUP BY transaction_hour
ORDER BY transaction_hour;


-- @query: F04 | Daily Fraud Trend with Day-over-Day Change and 7-Day Rolling Rate
-- Business Question: How do fraud volume and fraud rate change over time?
-- Techniques: CTE, LAG(), sliding window AVG() OVER (ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)
-- Explanation: Tracks daily transaction volume, fraud rate, prior-day change, and a smoothed 7-day rolling rate.
-- Result Interpretation: Look for sustained trend shifts or single-day spikes that could signal card-testing attacks
--   or temporal distribution drift (critical for chronological train/val/test split design).
-- Business Implication: Supports drift monitoring and incident alerting for fraud operations teams.
WITH daily_stats AS (
    SELECT
        transaction_day,
        COUNT(*)                                                            AS tx_count,
        COUNT(*) FILTER (WHERE is_fraud = 1)                                AS fraud_count,
        ROUND(100.0 * AVG(is_fraud), 4)                                     AS fraud_rate_pct,
        ROUND(SUM(transaction_amt) FILTER (WHERE is_fraud = 1), 2)          AS fraud_amount_usd
    FROM fraud.transactions
    GROUP BY transaction_day
)
SELECT
    transaction_day,
    tx_count,
    fraud_count,
    fraud_rate_pct,
    ROUND(
        fraud_rate_pct - LAG(fraud_rate_pct) OVER (ORDER BY transaction_day),
        4
    )                                                                       AS dod_rate_change_pp,
    ROUND(
        AVG(fraud_rate_pct) OVER (
            ORDER BY transaction_day
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ),
        4
    )                                                                       AS rolling_7d_fraud_rate_pct,
    fraud_amount_usd
FROM daily_stats
ORDER BY transaction_day;


-- @query: F05 | Genuine vs. Fraudulent Transaction Amount Distribution
-- Business Question: How do average, median, spread, and tail transaction amounts compare by class?
-- Techniques: Aggregate functions, PERCENTILE_CONT ordered-set aggregates, STDDEV
-- Explanation: Transaction amounts are typically heavily right-skewed, so medians and upper percentiles
--   must be inspected alongside means before choosing parametric vs. non-parametric tests.
-- Result Interpretation: Compare mean vs. median gap to assess skewness and extreme outlier influence.
-- Business Implication: Guides amount-based velocity checks and informs Phase 3 statistical test selection.
SELECT
    CASE WHEN is_fraud = 1 THEN 'Fraud' ELSE 'Genuine' END                  AS tx_class,
    COUNT(*)                                                                AS tx_count,
    ROUND(MIN(transaction_amt), 2)                                          AS min_amt,
    ROUND(PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY transaction_amt)::NUMERIC, 2) AS p25_amt,
    ROUND(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY transaction_amt)::NUMERIC, 2) AS median_amt,
    ROUND(AVG(transaction_amt), 2)                                          AS mean_amt,
    ROUND(STDDEV(transaction_amt), 2)                                       AS stddev_amt,
    ROUND(PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY transaction_amt)::NUMERIC, 2) AS p75_amt,
    ROUND(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY transaction_amt)::NUMERIC, 2) AS p95_amt,
    ROUND(PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY transaction_amt)::NUMERIC, 2) AS p99_amt,
    ROUND(MAX(transaction_amt), 2)                                          AS max_amt
FROM fraud.transactions
GROUP BY is_fraud
ORDER BY is_fraud;


-- @query: F06 | Amount Bucket Risk Profiling (Volume vs. Dollar Concentration)
-- Business Question: Which transaction amount tiers concentrate the highest fraud rate and dollar loss?
-- Techniques: CTE, CASE WHEN bucketing, window SUM() for share-of-total
-- Explanation: Compares each amount tier's share of total transactions vs. its share of fraud dollars.
-- Result Interpretation: Buckets where share_of_fraud_usd >> share_of_tx highlight disproportionate exposure.
-- Business Implication: Helps calibrate tiered review thresholds (e.g., manual review queue above high-exposure cutoffs).
WITH bucketed AS (
    SELECT
        CASE
            WHEN transaction_amt < 25    THEN '1. < $25'
            WHEN transaction_amt < 50    THEN '2. $25 - $49.99'
            WHEN transaction_amt < 100   THEN '3. $50 - $99.99'
            WHEN transaction_amt < 250   THEN '4. $100 - $249.99'
            WHEN transaction_amt < 500   THEN '5. $250 - $499.99'
            WHEN transaction_amt < 1000  THEN '6. $500 - $999.99'
            ELSE '7. >= $1,000'
        END                                                                 AS amount_bucket,
        is_fraud,
        transaction_amt
    FROM fraud.transactions
)
SELECT
    amount_bucket,
    COUNT(*)                                                                AS tx_count,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)                      AS share_of_tx_pct,
    COUNT(*) FILTER (WHERE is_fraud = 1)                                    AS fraud_count,
    ROUND(100.0 * AVG(is_fraud), 4)                                         AS fraud_rate_pct,
    ROUND(SUM(transaction_amt) FILTER (WHERE is_fraud = 1), 2)              AS fraud_amount_usd,
    ROUND(
        100.0 * COALESCE(SUM(transaction_amt) FILTER (WHERE is_fraud = 1), 0)
        / NULLIF(SUM(SUM(transaction_amt) FILTER (WHERE is_fraud = 1)) OVER (), 0),
        2
    )                                                                       AS share_of_fraud_usd_pct
FROM bucketed
GROUP BY amount_bucket
ORDER BY amount_bucket;


-- @query: F07 | Card Network and Funding Type Cross-Segment Risk
-- Business Question: How does fraud vary across card networks (card4) and card types (card6)?
-- Techniques: GROUP BY (multi-column), HAVING, conditional aggregation
-- Explanation: Evaluates fraud frequency and average amount across network x debit/credit combinations.
-- Result Interpretation: Compare credit vs. debit within each card network (filtering small segments via HAVING).
-- Business Implication: Supports card-program specific rules and chargeback-liability risk budgeting.
SELECT
    COALESCE(card4, 'MISSING')                                              AS card_network,
    COALESCE(card6, 'MISSING')                                              AS card_type,
    COUNT(*)                                                                AS tx_count,
    COUNT(*) FILTER (WHERE is_fraud = 1)                                    AS fraud_count,
    ROUND(100.0 * AVG(is_fraud), 4)                                         AS fraud_rate_pct,
    ROUND(AVG(transaction_amt), 2)                                          AS avg_tx_amt_usd,
    ROUND(SUM(transaction_amt) FILTER (WHERE is_fraud = 1), 2)              AS fraud_amount_usd
FROM fraud.transactions
GROUP BY COALESCE(card4, 'MISSING'), COALESCE(card6, 'MISSING')
HAVING COUNT(*) >= 500
ORDER BY fraud_rate_pct DESC;


-- @query: F08 | Identity Record Coverage vs. Fraud Risk
-- Business Question: Do transactions with associated device/identity metadata have a different fraud rate?
-- Techniques: LEFT JOIN, CASE WHEN, conditional aggregation
-- Explanation: Joins all transactions to fraud.identities without dropping records lacking identity rows.
-- Result Interpretation: Differences reflect both channel mix (e.g., digital goods vs. card-not-present flows)
--   and potential fraud risk — never treat missing identity solely as causation.
-- Business Implication: Validates whether `has_identity_record` is a high-signal missingness feature for ML.
SELECT
    CASE
        WHEN i.transaction_id IS NOT NULL THEN 'Has Identity Record'
        ELSE 'No Identity Record'
    END                                                                     AS identity_status,
    COUNT(*)                                                                AS tx_count,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)                      AS share_of_tx_pct,
    COUNT(*) FILTER (WHERE t.is_fraud = 1)                                  AS fraud_count,
    ROUND(100.0 * AVG(t.is_fraud), 4)                                       AS fraud_rate_pct,
    ROUND(SUM(t.transaction_amt) FILTER (WHERE t.is_fraud = 1), 2)          AS fraud_amount_usd
FROM fraud.transactions AS t
LEFT JOIN fraud.identities AS i
    ON t.transaction_id = i.transaction_id
GROUP BY 1
ORDER BY fraud_rate_pct DESC;


-- @query: F09 | Device Type and Top Browser Profiles (Identity Subset)
-- Business Question: Among transactions with identity data, which device/browser profiles have the highest fraud rate?
-- Techniques: INNER JOIN, GROUP BY, HAVING, RANK() window
-- Explanation: Restricts to matched identity rows via INNER JOIN to inspect device_type and id_31 (browser).
-- Result Interpretation: Review mobile vs. desktop patterns and specific browsers (minimum 250 transactions).
-- Business Implication: Highlights channels where device fingerprinting adds the greatest defensive value.
SELECT
    COALESCE(i.device_type, 'MISSING')                                      AS device_type,
    COALESCE(LOWER(TRIM(i.id_31)), 'MISSING')                               AS browser_info,
    COUNT(*)                                                                AS tx_count,
    COUNT(*) FILTER (WHERE t.is_fraud = 1)                                  AS fraud_count,
    ROUND(100.0 * AVG(t.is_fraud), 4)                                       AS fraud_rate_pct,
    ROUND(SUM(t.transaction_amt) FILTER (WHERE t.is_fraud = 1), 2)          AS fraud_amount_usd,
    RANK() OVER (ORDER BY AVG(t.is_fraud) DESC)                             AS risk_rank
FROM fraud.transactions AS t
INNER JOIN fraud.identities AS i
    ON t.transaction_id = i.transaction_id
GROUP BY COALESCE(i.device_type, 'MISSING'), COALESCE(LOWER(TRIM(i.id_31)), 'MISSING')
HAVING COUNT(*) >= 250
ORDER BY risk_rank
LIMIT 25;


-- @query: F10 | Purchaser vs. Recipient Email Domain Mismatch
-- Business Question: Does mismatch or presence of a recipient email domain signal elevated fraud risk?
-- Techniques: CASE WHEN, GROUP BY, string normalization (LOWER/TRIM)
-- Explanation: Classifies transactions by whether purchaser and recipient emails are present and match.
-- Result Interpretation: Compare fraud rates across 'Missing Both', 'Purchaser Only', 'Match', and 'Mismatch'.
-- Business Implication: Guides email-domain consistency features for Phase 4 feature engineering.
SELECT
    CASE
        WHEN p_emaildomain IS NULL AND r_emaildomain IS NULL THEN 'Both Missing'
        WHEN p_emaildomain IS NOT NULL AND r_emaildomain IS NULL THEN 'Purchaser Only'
        WHEN p_emaildomain IS NULL AND r_emaildomain IS NOT NULL THEN 'Recipient Only'
        WHEN LOWER(TRIM(p_emaildomain)) = LOWER(TRIM(r_emaildomain)) THEN 'Same Domain'
        ELSE 'Different Domains'
    END                                                                     AS email_match_status,
    COUNT(*)                                                                AS tx_count,
    COUNT(*) FILTER (WHERE is_fraud = 1)                                    AS fraud_count,
    ROUND(100.0 * AVG(is_fraud), 4)                                         AS fraud_rate_pct,
    ROUND(AVG(transaction_amt), 2)                                          AS avg_tx_amt_usd
FROM fraud.transactions
GROUP BY 1
ORDER BY fraud_rate_pct DESC;


-- @query: F11 | Highest-Risk Billing Region x Product Segments
-- Business Question: Which billing regions (addr1) within each product code exhibit the highest fraud rate?
-- Techniques: CTE, GROUP BY, HAVING, RANK() PARTITION BY
-- Explanation: Ranks top 3 riskiest addr1 regions per product_cd while enforcing >= 200 transactions per group.
-- Result Interpretation: Identifies regional hotspots without overfitting to tiny 1-2 transaction samples.
-- Business Implication: Assists geographic risk monitoring and localized rules reviews.
WITH region_product AS (
    SELECT
        COALESCE(product_cd, 'MISSING')                                     AS product_cd,
        addr1,
        COUNT(*)                                                            AS tx_count,
        COUNT(*) FILTER (WHERE is_fraud = 1)                                AS fraud_count,
        ROUND(100.0 * AVG(is_fraud), 4)                                     AS fraud_rate_pct,
        ROUND(SUM(transaction_amt) FILTER (WHERE is_fraud = 1), 2)          AS fraud_amount_usd
    FROM fraud.transactions
    WHERE addr1 IS NOT NULL
    GROUP BY COALESCE(product_cd, 'MISSING'), addr1
    HAVING COUNT(*) >= 200
),
ranked AS (
    SELECT
        *,
        RANK() OVER (PARTITION BY product_cd ORDER BY fraud_rate_pct DESC)  AS region_rank
    FROM region_product
)
SELECT
    product_cd,
    addr1,
    tx_count,
    fraud_count,
    fraud_rate_pct,
    fraud_amount_usd,
    region_rank
FROM ranked
WHERE region_rank <= 3
ORDER BY product_cd, region_rank;


-- @query: F12 | Match Flag (M4, M6) Missingness and Fraud Profile
-- Business Question: How do transaction verification flags (m4 and m6) correlate with fraud incidence?
-- Techniques: GROUP BY, HAVING, conditional aggregation
-- Explanation: Inspects fraud rates across masked verification match flags (e.g., T, F, M0, M1, M2, or NULL).
-- Result Interpretation: Sharp swings between 'T', 'F', and 'MISSING' validate match flags as predictive signals.
-- Business Implication: Supports encoding both explicit flag values and missingness indicators in ML models.
SELECT
    COALESCE(m4, 'MISSING')                                                 AS m4_flag,
    COALESCE(m6, 'MISSING')                                                 AS m6_flag,
    COUNT(*)                                                                AS tx_count,
    COUNT(*) FILTER (WHERE is_fraud = 1)                                    AS fraud_count,
    ROUND(100.0 * AVG(is_fraud), 4)                                         AS fraud_rate_pct,
    ROUND(SUM(transaction_amt) FILTER (WHERE is_fraud = 1), 2)              AS fraud_amount_usd
FROM fraud.transactions
GROUP BY COALESCE(m4, 'MISSING'), COALESCE(m6, 'MISSING')
HAVING COUNT(*) >= 200
ORDER BY fraud_rate_pct DESC;


-- @query: F13 | Top 3 Largest Fraudulent Transactions per Product Category
-- Business Question: What are the single largest fraud losses within each product_cd?
-- Techniques: CTE, ROW_NUMBER() PARTITION BY, LEFT JOIN view
-- Explanation: Surfaces extreme loss outliers for manual case-study review using the enriched view.
-- Result Interpretation: Inspect whether the biggest fraud events share common device, card, or email traits.
-- Business Implication: Helps analysts calibrate high-dollar escalation queues and manual investigation SOPs.
WITH ranked_fraud AS (
    SELECT
        transaction_id,
        COALESCE(product_cd, 'MISSING')                                     AS product_cd,
        transaction_day,
        transaction_hour,
        transaction_amt,
        card4,
        card6,
        device_type,
        p_emaildomain,
        ROW_NUMBER() OVER (
            PARTITION BY COALESCE(product_cd, 'MISSING')
            ORDER BY transaction_amt DESC, transaction_id ASC
        )                                                                   AS rn
    FROM fraud.v_transactions_enriched
    WHERE is_fraud = 1
)
SELECT
    product_cd,
    rn,
    transaction_id,
    transaction_day,
    transaction_hour,
    transaction_amt,
    card4,
    card6,
    device_type,
    p_emaildomain
FROM ranked_fraud
WHERE rn <= 3
ORDER BY product_cd, rn;


-- @query: F14 | Inter-Transaction Time Gap Proxy (card1 + addr1 Entity Proxy)
-- Business Question: Are unusually short gaps between transactions on the same card/region proxy linked to fraud?
-- Techniques: CTE, LAG() and LEAD() window functions, CASE WHEN bucketing
-- Explanation: IMPORTANT — card1 + addr1 is a proxy entity, NOT a verified unique customer ID.
--   Computes seconds since the previous transaction sharing (card1, addr1) ordered by transaction_dt.
-- Result Interpretation: Compare fraud rates for rapid bursts (< 60s, 1-5 min) vs. spaced transactions (> 24h).
-- Business Implication: Demonstrates leak-free velocity feature logic (note: only LAG uses past info; LEAD is
--   purely for offline EDA and MUST NOT be used as a prediction-time feature!).
WITH sequenced AS (
    SELECT
        transaction_id,
        is_fraud,
        transaction_amt,
        transaction_dt - LAG(transaction_dt) OVER (
            PARTITION BY card1, addr1
            ORDER BY transaction_dt, transaction_id
        )                                                                   AS secs_since_prev,
        LEAD(transaction_dt) OVER (
            PARTITION BY card1, addr1
            ORDER BY transaction_dt, transaction_id
        ) - transaction_dt                                                  AS secs_to_next
    FROM fraud.transactions
    WHERE card1 IS NOT NULL
      AND addr1 IS NOT NULL
)
SELECT
    CASE
        WHEN secs_since_prev IS NULL       THEN '1. First Observed'
        WHEN secs_since_prev < 60          THEN '2. < 1 min'
        WHEN secs_since_prev < 300         THEN '3. 1 - 5 min'
        WHEN secs_since_prev < 3600        THEN '4. 5 - 60 min'
        WHEN secs_since_prev < 86400       THEN '5. 1 - 24 hrs'
        ELSE '6. > 24 hrs'
    END                                                                     AS gap_bucket,
    COUNT(*)                                                                AS tx_count,
    COUNT(*) FILTER (WHERE is_fraud = 1)                                    AS fraud_count,
    ROUND(100.0 * AVG(is_fraud), 4)                                         AS fraud_rate_pct,
    ROUND(AVG(secs_to_next), 1)                                             AS avg_secs_to_next_eda_only
FROM sequenced
GROUP BY 1
ORDER BY 1;


-- @query: F15 | Pareto Concentration of Fraud Dollar Losses by Segment
-- Business Question: Which few product x card-network segments drive the majority of total fraud dollars?
-- Techniques: CTE, cumulative SUM() OVER (), percentage of grand total
-- Explanation: Ranks segments by total fraudulent dollar volume and computes cumulative % share.
-- Result Interpretation: Reveals whether fraud exposure is concentrated in 2-4 segments or spread uniformly.
-- Business Implication: Prioritizes engineering and risk-review resources where the financial exposure is largest.
WITH segment_loss AS (
    SELECT
        COALESCE(product_cd, 'MISSING')                                     AS product_cd,
        COALESCE(card4, 'MISSING')                                          AS card4,
        COUNT(*)                                                            AS tx_count,
        COUNT(*) FILTER (WHERE is_fraud = 1)                                AS fraud_count,
        COALESCE(SUM(transaction_amt) FILTER (WHERE is_fraud = 1), 0)       AS fraud_amount_usd
    FROM fraud.transactions
    GROUP BY COALESCE(product_cd, 'MISSING'), COALESCE(card4, 'MISSING')
    HAVING COUNT(*) >= 100
)
SELECT
    product_cd,
    card4,
    tx_count,
    fraud_count,
    ROUND(fraud_amount_usd, 2)                                              AS fraud_amount_usd,
    ROUND(
        100.0 * fraud_amount_usd / NULLIF(SUM(fraud_amount_usd) OVER (), 0),
        2
    )                                                                       AS pct_of_total_fraud_usd,
    ROUND(
        100.0 * SUM(fraud_amount_usd) OVER (ORDER BY fraud_amount_usd DESC)
        / NULLIF(SUM(fraud_amount_usd) OVER (), 0),
        2
    )                                                                       AS cumulative_fraud_usd_pct
FROM segment_loss
ORDER BY fraud_amount_usd DESC;


-- @query: F16 | Key Field Missingness Impact vs. Portfolio Baseline
-- Business Question: Does missingness in core columns (dist1, card2, p_emaildomain, r_emaildomain) align with higher fraud?
-- Techniques: UNION ALL, subquery baseline, conditional aggregation
-- Explanation: Benchmarks fraud rate when each field is NULL vs. populated against the overall fraud rate.
-- Result Interpretation: Large deltas between NULL and Present fraud rates indicate informative missingness
--   (data is likely NOT Missing Completely At Random — MCAR).
-- Business Implication: Justifies keeping missingness indicators rather than blindly dropping or mean-imputing rows.
WITH baseline AS (
    SELECT AVG(is_fraud) AS overall_rate FROM fraud.transactions
)
SELECT
    'dist1'                                                                 AS feature_name,
    CASE WHEN dist1 IS NULL THEN 'NULL' ELSE 'Present' END                  AS value_status,
    COUNT(*)                                                                AS tx_count,
    ROUND(100.0 * AVG(is_fraud), 4)                                         AS fraud_rate_pct,
    ROUND(AVG(is_fraud) / NULLIF((SELECT overall_rate FROM baseline), 0), 2) AS ratio_vs_baseline
FROM fraud.transactions
GROUP BY 2
UNION ALL
SELECT
    'card2',
    CASE WHEN card2 IS NULL THEN 'NULL' ELSE 'Present' END,
    COUNT(*),
    ROUND(100.0 * AVG(is_fraud), 4),
    ROUND(AVG(is_fraud) / NULLIF((SELECT overall_rate FROM baseline), 0), 2)
FROM fraud.transactions
GROUP BY 2
UNION ALL
SELECT
    'p_emaildomain',
    CASE WHEN p_emaildomain IS NULL THEN 'NULL' ELSE 'Present' END,
    COUNT(*),
    ROUND(100.0 * AVG(is_fraud), 4),
    ROUND(AVG(is_fraud) / NULLIF((SELECT overall_rate FROM baseline), 0), 2)
FROM fraud.transactions
GROUP BY 2
UNION ALL
SELECT
    'r_emaildomain',
    CASE WHEN r_emaildomain IS NULL THEN 'NULL' ELSE 'Present' END,
    COUNT(*),
    ROUND(100.0 * AVG(is_fraud), 4),
    ROUND(AVG(is_fraud) / NULLIF((SELECT overall_rate FROM baseline), 0), 2)
FROM fraud.transactions
GROUP BY 2
ORDER BY feature_name, value_status;
