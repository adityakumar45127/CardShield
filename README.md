# CardShield — Intelligent Credit Card Fraud Detection & Risk Analytics Platform

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PostgreSQL 18](https://img.shields.io/badge/PostgreSQL-18-336791.svg)](https://www.postgresql.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT Code](https://img.shields.io/badge/Code-Portfolio%20Project-green.svg)](#3-dataset-sources--licenses)

**Repository:** https://github.com/adityakumar45127/CardShield

---

## 1. Project Overview

**CardShield** is a modular, reproducible, end-to-end financial Data Science platform designed to demonstrate practical skills required for **Data Scientist, Fraud Analytics, Risk Analytics, Decision Science, and Machine Learning** roles at financial institutions.

It solves **two strictly independent prediction problems** inside one unified platform:

| Track | Question Answered | Dataset | Grain | Validation Strategy |
|---|---|---|---|---|
| **A. Fraud Detection** | *Is this transaction potentially fraudulent?* | IEEE-CIS Fraud Detection | Transaction-level | **Chronological split** by `TransactionDT` |
| **B. Credit Default Risk** | *Is this account likely to default next month?* | UCI Default of Credit Card Clients (350) | Account-level | **Stratified random split** |

> **Methodological Guarantee:** Dataset A and Dataset B originate from different institutions, countries, and time periods with **no shared customer identifiers**. They are kept in **separate PostgreSQL schemas (`fraud` vs. `credit`)**, separate ML pipelines, separate model directories, and separate Streamlit tabs.

---

## 2. Business Problem

Financial institutions manage two tightly coupled yet distinct risk challenges:
1. **Payment Fraud (Authorization-Time):** High-velocity, severely imbalanced card-not-present attacks where false negatives create direct chargeback losses and false positives decline legitimate customers.
2. **Credit Default Risk (Account-Level):** Portfolio repayment risk where lenders need **well-calibrated probabilities**, transparent early-warning indicators, and fairness/governance auditing before making any exposure decision.

---

## 3. Dataset Sources & Licenses

| Dataset | Source | License / Terms | Required Local Path (Git-ignored) |
|---|---|---|---|
| **IEEE-CIS Fraud Detection** | [Kaggle Competition](https://www.kaggle.com/competitions/ieee-fraud-detection) (Vesta Corporation) | Kaggle competition rules; accept terms before download; do **not** redistribute raw data | `data/raw/ieee_cis/train_transaction.csv`, `data/raw/ieee_cis/train_identity.csv` |
| **UCI Default of Credit Card Clients (ID 350)** | [UCI Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (Yeh & Lien, 2009) | **CC BY 4.0** (attribution required) | `data/raw/uci_credit/default_of_credit_card_clients.xls` (or `.csv`, or `--fetch-uci`) |

- Only **labeled** IEEE-CIS training files are used for modeling and evaluation; unlabeled competition `test_*.csv` files are never used to report metrics.
- See [data/README.md](data/README.md) for complete schemas, column families, and undocumented-code notes.

---

## 4. Architecture Diagram

```mermaid
flowchart TD
    subgraph A["Track A: Transaction Fraud (IEEE-CIS)"]
        A1["Raw CSVs<br/>train_transaction + train_identity"] --> A2["Schema Check & Bulk COPY<br/>(src/data_ingestion.py)"]
        A2 --> A3["PostgreSQL: fraud schema<br/>16 SQL Queries (F01-F16)"]
        A3 --> A4["EDA & Statistical Tests<br/>(01_fraud_eda.ipynb)"]
        A4 --> A5["Chronological Split (70/15/15)<br/>& Train-Only Aggregator"]
        A5 --> A6["LR, DT, RF, XGBoost,<br/>Isolation Forest (src/fraud_model.py)"]
        A6 --> A7["SHAP, PSI Drift & FP/FN<br/>Error Analysis"]
    end

    subgraph B["Track B: Credit Default Risk (UCI 350)"]
        B1["Raw File / ucimlrepo"] --> B2["Code Audit & 6-Mo Unpivot<br/>(src/data_ingestion.py)"]
        B2 --> B3["PostgreSQL: credit schema<br/>12 SQL Queries (C01-C12)"]
        B3 --> B4["EDA & Statistical Tests<br/>(04_credit_risk_eda.ipynb)"]
        B4 --> B5["Stratified Split (70/15/15)<br/>& Behavioral Ratios"]
        B5 --> B6["LR, DT, RF, XGBoost<br/>+ Sigmoid Calibration"]
        B6 --> B7["SHAP & Exploratory<br/>Fairness Subgroup Audit"]
    end

    A7 --> D["6-Page Streamlit Dashboard<br/>(dashboard/app.py)"]
    B7 --> D
```

---

## 5. Tech Stack

- **Languages:** Python 3.12, SQL (PostgreSQL 18)
- **Data & Database:** Pandas, NumPy, PyArrow (Parquet), SQLAlchemy, `psycopg2-binary`, `python-dotenv`
- **Statistics:** SciPy, Statsmodels (Wilson score CIs, Welch's t-test, Mann–Whitney U, Chi-square, Cramér's *V*, Cohen's *d*, rank-biserial *r*, Holm–Bonferroni)
- **Machine Learning:** Scikit-learn, XGBoost (`hist`), Imbalanced-learn (optional in-pipeline SMOTE), Joblib
- **Explainability & Monitoring:** SHAP (`TreeExplainer` & `LinearExplainer`), Population Stability Index (PSI)
- **Visualization & UI:** Matplotlib, Seaborn, Plotly, Streamlit
- **Quality & Tooling:** Pytest (**35 passing unit tests**), JupyterLab, Git/GitHub

---

## 6. SQL Analytics (28 Live-Verified Business Queries — PostgreSQL 18.4)

PostgreSQL separates `fraud` and `credit` into isolated schemas ([sql/schema.sql](sql/schema.sql)), loaded via chunked `COPY FROM STDIN`:
- `fraud.transactions`: **590,540 rows** | `fraud.identities`: **144,233 rows** (`0` orphans)
- `credit.clients`: **30,000 rows** | `credit.monthly_statements`: **180,000 normalized rows** (`2005-04-01`–`2005-09-01`)
- **Live Execution Audit ([reports/postgresql_validation_report.md](reports/postgresql_validation_report.md)):** **`28 / 28` PASSED (`0` failed)** against local **PostgreSQL 18.4**.

- **Fraud Suite ([sql/fraud_analysis.sql](sql/fraud_analysis.sql)):** `F01`–`F16` (16 queries)
- **Credit Suite ([sql/credit_risk_analysis.sql](sql/credit_risk_analysis.sql)):** `C01`–`C12` (12 queries)

**Highlighted Live Query Findings:**
- **`F01`:** 590,540 tx | 20,663 fraud (**3.4990%**) | **\$79.74M** total | **\$3.08M** fraud (**3.8674%** dollar share).
- **`F02`:** `ProductCD = C` has the highest **fraud rate (11.69%, 3.34× baseline)**, while `ProductCD = W` drives **\$2.05M (66.6%)** of total gross fraud dollars.
- **`F08`:** Transactions **with** identity records (`24.42%`) show **7.85%** fraud vs **2.09%** without (**3.75×** higher).
- **`C01`:** 30,000 clients | 6,636 default (**22.12%**) | **NT\$ 5.02B** total credit limit | **NT\$ 863.4M** defaulted limit (**17.18%** limit-weighted default rate).
- **`C02`:** Undocumented `PAY_0 = 0` accounts represent **49.12%** of the portfolio (`12.81%` default); default spikes to **33.95%** at `1m` delay and **69.14%** at `2m` delay (**3.13×** baseline).
- **`C08`:** Chronic delinquency exhibits a sharp dose-response curve: `0` delayed months → **11.71%**, `3` → **50.87%**, `6/6` → **70.32%**.

Demonstrates `SELECT`, `WHERE`, `GROUP BY`, `HAVING`, `INNER JOIN`, `LEFT JOIN`, `CASE WHEN`, `NULLIF`, subqueries, CTEs, `ROW_NUMBER()`, `RANK()`, `NTILE()`, `LAG()`, `LEAD()`, rolling 7-day windows, `PERCENTILE_CONT`, conditional aggregation (`FILTER WHERE`), and date/time functions (`DATE_TRUNC`, `EXTRACT`, `TO_CHAR`).

**Example — Daily Fraud Trend with Day-over-Day Change & 7-Day Rolling Rate (`F04`):**
```sql
WITH daily_stats AS (
    SELECT
        transaction_day,
        COUNT(*) AS tx_count,
        COUNT(*) FILTER (WHERE is_fraud = 1) AS fraud_count,
        ROUND(100.0 * AVG(is_fraud), 4) AS fraud_rate_pct
    FROM fraud.transactions
    GROUP BY transaction_day
)
SELECT
    transaction_day,
    fraud_rate_pct,
    ROUND(fraud_rate_pct - LAG(fraud_rate_pct) OVER (ORDER BY transaction_day), 4) AS dod_rate_change_pp,
    ROUND(AVG(fraud_rate_pct) OVER (ORDER BY transaction_day ROWS BETWEEN 6 PRECEDING AND CURRENT ROW), 4) AS rolling_7d_fraud_rate_pct
FROM daily_stats
ORDER BY transaction_day;
```

> **Schema Integrity Note:** IEEE-CIS has no verified unique `customer_id`; query `F14` explicitly uses `(card1, addr1)` as a documented proxy and flags `LEAD()` as EDA-only (never used as a prediction-time feature).

---

## 7. Exploratory Data Analysis & Statistical Analysis

- **Notebooks:** [01_fraud_eda.ipynb](notebooks/01_fraud_eda.ipynb) and [04_credit_risk_eda.ipynb](notebooks/04_credit_risk_eda.ipynb).
- **Automated Statistical Engine:** [src/statistical_analysis.py](src/statistical_analysis.py) generates `reports/statistical_analysis_report.json` and `.md`.
- Every hypothesis test checks assumptions first (skewness & variance ratio / expected cell counts), reports **95% confidence intervals** (Wilson score CI for proportions; Welch CI for mean differences), pairs *p*-values with **effect sizes**, applies **Holm–Bonferroni** adjustment, and states that *association does not prove causation*.

---

## 8. Feature Engineering & Leakage Prevention

- **Chronological split & embargo guard:** [src/preprocessing.py](src/preprocessing.py) verifies `max(train.TransactionDT) <= min(val.TransactionDT)` and `max(val.TransactionDT) <= min(test.TransactionDT)`.
- **Train-only fitting:** `FraudTrainFittedAggregator` fits product-level amount z-scores and `card1` / `P_emaildomain` frequencies strictly on `X_train`; `ColumnTransformer` imputers, scalers, and `OneHotEncoder(handle_unknown="ignore", min_frequency=10)` fit strictly on `X_train`.
- **Credit undocumented codes:** `EDUCATION` (`0,5,6→4`) and `MARRIAGE` (`0→3`) preserve explicit `*_undocumented_flag` indicators. `SEX` is excluded from predictive modeling by default and retained solely for post-hoc fairness auditing.

---

## 9. Machine Learning & Model Evaluation Results

> **Real Measured Results (Track A — IEEE-CIS, Post-Caveat-1 Upgrade):** Promoted **`exp5_full_413k_tuned_xgb_earlystop`** trained on **ALL 413,378 chronological training rows** + **80 train-selected non-redundant `V*` features** (`125` raw features total; native NaN handling; regularized XGBoost with validation early stopping, `best_iter=992`), evaluated **once** on the untouched future **88,581-row test set** (`3,083` actual fraud = `0.0348` random PR-AUC baseline). Earlier baseline comparison rows (`random_forest`, `decision_tree`, `logistic_regression`, `isolation_forest`) reflect the 200K core-feature benchmark; see [reports/fraud_experiments.md](reports/fraud_experiments.md) for the full controlled 7-experiment ablation (`exp0`–`exp6`).

> **Real Measured Results (Track B — UCI 350):** Trained on **21,000** stratified rows (`train_default_rate = 22.1190%`), thresholds tuned strictly on **validation (4,500 rows)**, evaluated **once** on the untouched **4,500-row test set** (`test_default_rate = 22.1333%` random PR-AUC baseline). `SEX` excluded from predictive features.

| Track | Model | Paradigm | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Thr (Val F1) | Precision | Recall | F1 | FPR | FNR |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fraud (IEEE-CIS) | **XGBoost (`413K + 80 V*`, tuned)** | Supervised | **0.5527** | **0.4922** | **0.8987** | 0.77 | 0.5219 | 0.4557 | 0.4866 | 0.0151 | 0.5443 |
| Fraud (IEEE-CIS) | Random Forest (`200K`, core) | Supervised | 0.4743 | 0.4540 | 0.8795 | 0.65 | 0.5154 | 0.4661 | 0.4895 | 0.0158 | 0.5339 |
| Fraud (IEEE-CIS) | Decision Tree (`200K`, core) | Supervised | 0.3408 | 0.3389 | 0.8280 | 0.90 | 0.4950 | 0.3701 | 0.4235 | 0.0136 | 0.6299 |
| Fraud (IEEE-CIS) | Logistic Regression (`200K`, core) | Supervised | 0.3475 | 0.3241 | 0.8251 | 0.84 | 0.3846 | 0.3357 | 0.3585 | 0.0194 | 0.6643 |
| Fraud (IEEE-CIS) | Isolation Forest (`200K`, core) | Unsupervised | 0.1053 | 0.0722 | 0.6859 | 0.72 | 0.0833 | 0.2160 | 0.1203 | 0.0857 | 0.7840 |
| Credit (UCI 350) | **Random Forest** *(val best)* | Supervised | **0.5560** | 0.5561 | **0.7821** | 0.54 | 0.5362 | 0.5502 | 0.5431 | 0.1353 | 0.4498 |
| Credit (UCI 350) | XGBoost | Supervised | 0.5534 | **0.5667** | **0.7821** | 0.54 | 0.5013 | 0.5853 | 0.5401 | 0.1655 | 0.4147 |
| Credit (UCI 350) | Logistic Regression | Supervised | 0.5327 | 0.5245 | 0.7736 | 0.54 | 0.4825 | 0.5823 | 0.5278 | 0.1775 | 0.4177 |
| Credit (UCI 350) | Decision Tree | Supervised | 0.5231 | 0.5292 | 0.7662 | 0.52 | 0.4970 | 0.5823 | 0.5363 | 0.1675 | 0.4177 |

**Key Calibration Result (Track B — Selected Random Forest):**
- Class-weighting shifted raw predicted probabilities upward (uncalibrated test **Brier = `0.1649`**, **ECE = `0.1643`**).
- Sigmoid calibration (`CalibratedClassifierCV`, `cv=3` on train only) cut **Brier to `0.1348` (−18.3%)** and **ECE to `0.0139` (−91.5%)**.

**Key Real Statistical Findings (`reports/fraud_stats.json`, N = 590,540; `reports/credit_stats.json`, N = 30,000):**
- **Fraud overall rate:** **3.4990%** (20,663 fraud / 569,877 genuine; 95% Wilson CI `[3.4524%, 3.5462%]`).
- **`TransactionAmt` skew lesson:** Mean is \$149.24 (fraud) vs. \$134.51 (genuine), so a naive Welch's *t*-test looks highly significant (*p* = `3.85e-19`). However, extreme skewness (`5.46` / `14.67`) makes **Mann–Whitney U** the appropriate primary test: ***p* = `0.2259`** (Holm *p* = `0.4518`, rank-biserial *r* = `-0.0049` negligible). On `log1p(TransactionAmt)`, Welch's *t*-test agrees (*p* = `0.2412`, Cohen's *d* = `-0.0097`).
- **Large-N effect-size lesson:** `card4` yields Chi-square *p* = `1.45e-78` yet Cramér's *V* = **`0.0250` (negligible)**. In contrast, `ProductCD` (*V* = **`0.1684`**), `has_identity_record` (*V* = **`0.1345`**), and `card6` (*V* = **`0.1005`**) show meaningful associations (note: `card6` failed expected-count assumption `min_expected = 0.52` due to rare card categories).
- **Credit default overall rate:** **22.1200%** (6,636 default / 23,364 non-default; 95% Wilson CI `[21.6539%, 22.5932%]`). Undocumented codes confirmed: `EDUCATION: [0, 5, 6]`, `MARRIAGE: [0]`, `PAY_0..6: [-2, 0]`.
- **Strongest credit associations:** `pay0_group` (*V* = **`0.3698`**, medium), `LIMIT_BAL` (*r* = **`-0.2356`**), `PAY_AMT1` (*r* = **`-0.2226`**), `util_ratio` (*r* = **`0.1015`**); `AGE`/`EDUCATION`/`MARRIAGE` show negligible effect sizes (*r* = `0.0072`, *V* = `0.0738`, *V* = `0.0345`).

See [reports/evaluation_report.md](reports/evaluation_report.md) for full details including XGBoost's `max_recall_at_fpr<=5%` operating point (`threshold=0.57` → `61.11%` test recall, `5.74%` test FPR).

---

## 10. SHAP Explainability & Drift Monitoring

Implemented in [src/explainability.py](src/explainability.py) and [notebooks/06_model_explainability.ipynb](notebooks/06_model_explainability.ipynb):
- **Global explanations:** Mean `|SHAP|` importance, beeswarm summary plots, and top-feature dependence plots.
- **Local explanations:** Per-transaction and per-client attribution bar charts + plain-language text notes (*"statistical model associations, not causation"*).
- **Drift monitoring:** Population Stability Index (PSI) comparing training vs. chronological test numeric distributions (`<0.10` Stable, `0.10–0.25` Moderate Shift, `>=0.25` Significant Shift).
- **Error analysis:** Dollar exposure and volume breakdown across `TP`, `FP`, `FN`, and `TN`.

---

## 11. Interactive Streamlit Dashboard (6 Pages)

1. **Executive Overview** (`dashboard/app.py`) — Dual-pipeline KPIs separating historical labels from predicted alerts.
2. **Fraud Analytics** (`pages/1_Fraud_Analytics.py`) — Daily trends, `log1p` amount density, segment risk explorer, gross exposure with assumptions.
3. **Fraud Prediction** (`pages/2_Fraud_Prediction.py`) — Live scoring form + risk tier + local SHAP chart.
4. **Credit Risk Analytics** (`pages/3_Credit_Risk_Analytics.py`) — `PAY_0` audit, limit quintiles, utilization bands, fairness table.
5. **Credit Risk Prediction** (`pages/4_Credit_Risk_Prediction.py`) — Calibrated scoring + SHAP chart + limitations disclaimer.
6. **Model Performance** (`pages/5_Model_Performance.py`) — Separate Fraud & Credit tabs with confusion matrices & reliability calibration plots.

*Screenshots:* After running the dashboard locally on real data, capture screenshots into `reports/screenshots/` and embed them here.

---

## 12. Business Impact and Financial Risk Applications

> **Important Disclaimer:** No real-world savings or live production fraud reductions are claimed. Any operational impact figures below should be treated solely as **clearly labeled hypothetical scenario frameworks** until measured on live institution data:

- **Tiered Fraud Decisioning (Hypothetical Framework):** Routing high-score transactions to manual review or step-up authentication (3DS/OTP) balances `FN` loss (`sum of missed fraud amounts`) against `FP` customer friction (`manual review cost + declined-margin loss`). Using an illustrative formula:
  `Net Operational Value = (TP_value × recovery_rate) − (FP_count × review_cost_per_alert) − (FP_value × false_decline_churn_rate)`.
- **Early-Warning Credit Collections:** Calibrated default probabilities support proportional outreach (SMS reminders → structured repayment plans) rather than binary accept/reject decisions.
- **SQL Portfolio Monitoring:** Queries `F04`, `F15`, and `C06` demonstrate repeatable executive reporting for fraud-ops spikes, Pareto exposure concentration, and monthly delinquency roll rates.

See [reports/business_insights.md](reports/business_insights.md) for detailed, assumption-transparent recommendations.

---

## 13. Installation & Setup (Windows PowerShell)

```powershell
# 1. Clone repository
git clone https://github.com/adityakumar45127/CardShield.git
cd CardShield

# 2. Create virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Configure environment variables (never commit .env)
Copy-Item .env.example .env
# Edit .env with your local PostgreSQL password

# 4. Ensure PostgreSQL bin is on PATH (adjust version if needed)
$env:PATH += ";C:\Program Files\PostgreSQL\18\bin"
psql -U postgres -c "CREATE DATABASE cardshield;"
```

---

## 14. How to Run the Full Pipeline

```powershell
# Phase 1: Inspect raw dataset schemas
python -m src.inspect_schemas --sample-rows 50000

# Phase 2: Initialize PostgreSQL schemas, ingest data & run all 28 SQL queries
python -m src.data_ingestion --init-schema
python -m src.data_ingestion --dataset credit --truncate --fetch-uci
python -m src.data_ingestion --dataset fraud --truncate --chunk-size 50000
python -m src.sql_runner --validate-only
python -m src.sql_runner --suite all --export

# Phase 3: Run statistical hypothesis tests & EDA notebooks
python -m src.statistical_analysis --dataset all
jupyter lab notebooks/01_fraud_eda.ipynb notebooks/04_credit_risk_eda.ipynb

# Phase 4: Build leak-free chronological Parquet splits for fraud
jupyter lab notebooks/02_fraud_feature_engineering.ipynb

# Phase 5: Train & evaluate 5 fraud models
python -m src.fraud_model --max-train-rows 200000   # omit flag if 16GB+ RAM

# Phase 6: Train, calibrate & audit 4 credit default models
python -m src.credit_risk_model --fetch-uci

# Phase 7: Run SHAP explainability, PSI stability & consolidate comparison CSV
jupyter lab notebooks/06_model_explainability.ipynb
python -c "from src.explainability import consolidate_model_comparisons; consolidate_model_comparisons()"

# Phase 8: Launch Streamlit dashboard
streamlit run dashboard/app.py

# Phase 9: Run automated unit tests (35 tests)
pytest -v
```

---

## 15. Limitations, Responsible AI & Future Improvements

- **Public benchmark limitations:** IEEE-CIS contains anonymized Vesta features without true customer IDs or calendar timestamps; UCI 350 reflects a single Taiwanese bank cohort from 2005 with undocumented category codes.
- **Not production-ready as-is:** Real deployment requires external/out-of-time validation, model risk governance (SR 11-7 style documentation), formal fairness audits, real-time feature stores, and live feedback-loop monitoring.
- **Future enhancements:** Incorporate selected high-signal `V*` features via train-only mutual-information/correlation pruning, add LightGBM/CatBoost benchmarks, build MLflow experiment tracking, containerize with Docker Compose, and add CI via GitHub Actions.
