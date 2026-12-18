-- =============================================================================
-- CardShield PostgreSQL Schema
-- =============================================================================
-- Architectural Principle:
--   Dataset A (IEEE-CIS Fraud Detection) and Dataset B (UCI Default of Credit
--   Card Clients) live in SEPARATE PostgreSQL schemas (`fraud` and `credit`)
--   with NO foreign keys or joins between them.
--
-- Performance Note:
--   `fraud.transactions` stores all core, card, address, distance, email, C*,
--   D*, and M* columns (~55 columns) for fast SQL analytics on student laptops.
--   The 339 anonymized V* columns remain in the raw CSV / Phase 4 Parquet
--   pipeline for ML feature selection without bloating PostgreSQL storage.
-- =============================================================================

CREATE SCHEMA IF NOT EXISTS fraud;
CREATE SCHEMA IF NOT EXISTS credit;

-- -----------------------------------------------------------------------------
-- SCHEMA 1: fraud (IEEE-CIS Transaction-Level Fraud Detection)
-- -----------------------------------------------------------------------------
DROP VIEW IF EXISTS fraud.v_transactions_enriched;
DROP TABLE IF EXISTS fraud.identities;
DROP TABLE IF EXISTS fraud.transactions;

CREATE TABLE fraud.transactions (
    transaction_id      BIGINT          PRIMARY KEY,
    is_fraud            SMALLINT        NOT NULL CHECK (is_fraud IN (0, 1)),
    -- TransactionDT is a relative offset in seconds from an undisclosed origin
    transaction_dt      BIGINT          NOT NULL CHECK (transaction_dt >= 0),
    transaction_day     INTEGER         NOT NULL CHECK (transaction_day >= 0),
    transaction_hour    SMALLINT        NOT NULL CHECK (transaction_hour BETWEEN 0 AND 23),
    transaction_amt     NUMERIC(14, 2)  NOT NULL CHECK (transaction_amt >= 0),
    product_cd          VARCHAR(10),

    -- Masked card attributes (NOTE: no verified unique customer_id exists)
    card1               INTEGER,
    card2               NUMERIC(10, 2),
    card3               NUMERIC(10, 2),
    card4               VARCHAR(30),
    card5               NUMERIC(10, 2),
    card6               VARCHAR(30),

    -- Masked billing region & distance indicators
    addr1               NUMERIC(10, 2),
    addr2               NUMERIC(10, 2),
    dist1               NUMERIC(14, 2),
    dist2               NUMERIC(14, 2),

    -- Email domains
    p_emaildomain       VARCHAR(100),
    r_emaildomain       VARCHAR(100),

    -- Vesta counting features (C1-C14)
    c1                  NUMERIC(14, 2),
    c2                  NUMERIC(14, 2),
    c3                  NUMERIC(14, 2),
    c4                  NUMERIC(14, 2),
    c5                  NUMERIC(14, 2),
    c6                  NUMERIC(14, 2),
    c7                  NUMERIC(14, 2),
    c8                  NUMERIC(14, 2),
    c9                  NUMERIC(14, 2),
    c10                 NUMERIC(14, 2),
    c11                 NUMERIC(14, 2),
    c12                 NUMERIC(14, 2),
    c13                 NUMERIC(14, 2),
    c14                 NUMERIC(14, 2),

    -- Vesta timedelta features (D1-D15)
    d1                  NUMERIC(14, 2),
    d2                  NUMERIC(14, 2),
    d3                  NUMERIC(14, 2),
    d4                  NUMERIC(14, 2),
    d5                  NUMERIC(14, 2),
    d6                  NUMERIC(14, 2),
    d7                  NUMERIC(14, 2),
    d8                  NUMERIC(14, 2),
    d9                  NUMERIC(14, 2),
    d10                 NUMERIC(14, 2),
    d11                 NUMERIC(14, 2),
    d12                 NUMERIC(14, 2),
    d13                 NUMERIC(14, 2),
    d14                 NUMERIC(14, 2),
    d15                 NUMERIC(14, 2),

    -- Vesta match flags (M1-M9)
    m1                  VARCHAR(10),
    m2                  VARCHAR(10),
    m3                  VARCHAR(10),
    m4                  VARCHAR(10),
    m5                  VARCHAR(10),
    m6                  VARCHAR(10),
    m7                  VARCHAR(10),
    m8                  VARCHAR(10),
    m9                  VARCHAR(10)
);

CREATE TABLE fraud.identities (
    transaction_id      BIGINT          PRIMARY KEY
                                        REFERENCES fraud.transactions(transaction_id)
                                        ON DELETE CASCADE,
    id_01               NUMERIC(12, 4),
    id_02               NUMERIC(14, 4),
    id_03               NUMERIC(12, 4),
    id_04               NUMERIC(12, 4),
    id_05               NUMERIC(12, 4),
    id_06               NUMERIC(12, 4),
    id_07               NUMERIC(12, 4),
    id_08               NUMERIC(12, 4),
    id_09               NUMERIC(12, 4),
    id_10               NUMERIC(12, 4),
    id_11               NUMERIC(12, 4),
    id_12               VARCHAR(50),
    id_13               NUMERIC(12, 4),
    id_14               NUMERIC(12, 4),
    id_15               VARCHAR(50),
    id_16               VARCHAR(50),
    id_17               NUMERIC(12, 4),
    id_18               NUMERIC(12, 4),
    id_19               NUMERIC(12, 4),
    id_20               NUMERIC(12, 4),
    id_21               NUMERIC(12, 4),
    id_22               NUMERIC(12, 4),
    id_23               VARCHAR(100),
    id_24               NUMERIC(12, 4),
    id_25               NUMERIC(12, 4),
    id_26               NUMERIC(12, 4),
    id_27               VARCHAR(50),
    id_28               VARCHAR(50),
    id_29               VARCHAR(50),
    id_30               VARCHAR(100),
    id_31               VARCHAR(100),
    id_32               NUMERIC(12, 4),
    id_33               VARCHAR(50),
    id_34               VARCHAR(50),
    id_35               VARCHAR(20),
    id_36               VARCHAR(20),
    id_37               VARCHAR(20),
    id_38               VARCHAR(20),
    device_type         VARCHAR(30),
    device_info         VARCHAR(255)
);

-- Indexes for fast analytical filtering, grouping, and windowing
CREATE INDEX idx_fraud_tx_is_fraud      ON fraud.transactions(is_fraud);
CREATE INDEX idx_fraud_tx_dt            ON fraud.transactions(transaction_dt);
CREATE INDEX idx_fraud_tx_day_hour      ON fraud.transactions(transaction_day, transaction_hour);
CREATE INDEX idx_fraud_tx_product       ON fraud.transactions(product_cd);
CREATE INDEX idx_fraud_tx_card1_addr1   ON fraud.transactions(card1, addr1, transaction_dt);
CREATE INDEX idx_fraud_tx_card4_card6   ON fraud.transactions(card4, card6);
CREATE INDEX idx_fraud_tx_p_email       ON fraud.transactions(p_emaildomain);
CREATE INDEX idx_fraud_id_device_type   ON fraud.identities(device_type);

-- Reusable LEFT JOIN view preserving all transactions
CREATE VIEW fraud.v_transactions_enriched AS
SELECT
    t.*,
    (i.transaction_id IS NOT NULL) AS has_identity_record,
    i.device_type,
    i.device_info,
    i.id_12,
    i.id_15,
    i.id_23,
    i.id_30 AS os_info,
    i.id_31 AS browser_info,
    i.id_33 AS screen_resolution,
    i.id_34 AS match_status
FROM fraud.transactions AS t
LEFT JOIN fraud.identities AS i
    ON t.transaction_id = i.transaction_id;

COMMENT ON TABLE fraud.transactions IS 'IEEE-CIS labeled training transactions (core analytics columns). Never join to credit schema.';
COMMENT ON TABLE fraud.identities IS 'IEEE-CIS device/identity metadata for a subset of training transactions.';


-- -----------------------------------------------------------------------------
-- SCHEMA 2: credit (UCI Default of Credit Card Clients - Account-Level)
-- -----------------------------------------------------------------------------
DROP TABLE IF EXISTS credit.monthly_statements;
DROP TABLE IF EXISTS credit.clients;

CREATE TABLE credit.clients (
    client_id           INTEGER         PRIMARY KEY,
    limit_bal           NUMERIC(14, 2)  NOT NULL CHECK (limit_bal >= 0),
    sex_raw             SMALLINT        NOT NULL,
    sex_label           VARCHAR(20)     NOT NULL,
    education_raw       SMALLINT        NOT NULL,
    education_label     VARCHAR(30)     NOT NULL,
    marriage_raw        SMALLINT        NOT NULL,
    marriage_label      VARCHAR(20)     NOT NULL,
    age                 SMALLINT        NOT NULL CHECK (age > 0),

    -- Repayment status (Sep 2005 = pay_0, Aug = pay_2 ... Apr = pay_6)
    -- Raw codes preserved so undocumented codes (-2, 0) remain auditable.
    pay_0               SMALLINT        NOT NULL,
    pay_2               SMALLINT        NOT NULL,
    pay_3               SMALLINT        NOT NULL,
    pay_4               SMALLINT        NOT NULL,
    pay_5               SMALLINT        NOT NULL,
    pay_6               SMALLINT        NOT NULL,

    -- Bill statement amounts in NT dollars (Sep -> Apr 2005)
    bill_amt1           NUMERIC(14, 2)  NOT NULL,
    bill_amt2           NUMERIC(14, 2)  NOT NULL,
    bill_amt3           NUMERIC(14, 2)  NOT NULL,
    bill_amt4           NUMERIC(14, 2)  NOT NULL,
    bill_amt5           NUMERIC(14, 2)  NOT NULL,
    bill_amt6           NUMERIC(14, 2)  NOT NULL,

    -- Previous payment amounts in NT dollars (Sep -> Apr 2005)
    pay_amt1            NUMERIC(14, 2)  NOT NULL,
    pay_amt2            NUMERIC(14, 2)  NOT NULL,
    pay_amt3            NUMERIC(14, 2)  NOT NULL,
    pay_amt4            NUMERIC(14, 2)  NOT NULL,
    pay_amt5            NUMERIC(14, 2)  NOT NULL,
    pay_amt6            NUMERIC(14, 2)  NOT NULL,

    default_next_month  SMALLINT        NOT NULL CHECK (default_next_month IN (0, 1))
);

-- Normalized long-format table (6 rows per client: Apr 2005 -> Sep 2005)
-- Enables clean time-series SQL (LAG, LEAD, rolling windows, DATE_TRUNC).
CREATE TABLE credit.monthly_statements (
    client_id           INTEGER         NOT NULL
                                        REFERENCES credit.clients(client_id)
                                        ON DELETE CASCADE,
    month_index         SMALLINT        NOT NULL CHECK (month_index BETWEEN 1 AND 6),
    statement_month     DATE            NOT NULL,
    pay_status          SMALLINT        NOT NULL,
    bill_amt            NUMERIC(14, 2)  NOT NULL,
    pay_amt             NUMERIC(14, 2)  NOT NULL,
    PRIMARY KEY (client_id, month_index)
);

CREATE INDEX idx_credit_clients_default   ON credit.clients(default_next_month);
CREATE INDEX idx_credit_clients_limit     ON credit.clients(limit_bal);
CREATE INDEX idx_credit_clients_pay0      ON credit.clients(pay_0);
CREATE INDEX idx_credit_clients_edu       ON credit.clients(education_raw);
CREATE INDEX idx_credit_stmt_month        ON credit.monthly_statements(statement_month);
CREATE INDEX idx_credit_stmt_status       ON credit.monthly_statements(pay_status);

COMMENT ON TABLE credit.clients IS 'UCI Default of Credit Card Clients (Dataset 350). Never join to fraud schema.';
COMMENT ON TABLE credit.monthly_statements IS 'Normalized 6-month billing & repayment history (Apr-Sep 2005) derived from credit.clients.';
