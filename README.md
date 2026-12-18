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

## 6. SQL Analytics (28 Documented Business Queries)

PostgreSQL separates `fraud` and `credit` into isolated schemas ([sql/schema.sql](sql/schema.sql)), including a normalized long-format `credit.monthly_statements` table (6 rows per client with real `DATE` values `'2005-04-01'`–`'2005-09-01'`) for time-series window analytics.

- **Fraud Suite ([sql/fraud_analysis.sql](sql/fraud_analysis.sql)):** `F01`–`F16` (16 queries)
- **Credit Suite ([sql/credit_risk_analysis.sql](sql/credit_risk_analysis.sql)):** `C01`–`C12` (12 queries)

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

> **Strict Anti-Fabrication Policy:** This repository contains **zero fabricated or placeholder benchmark scores**. Run the training commands locally on the real datasets to populate `reports/fraud_model_comparison.csv`, `reports/credit_model_comparison.csv`, and `reports/model_comparison.csv`.

| Track | Model | Paradigm | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Precision | Recall | F1 | FPR | FNR |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fraud (IEEE-CIS) | Logistic Regression | Supervised | *Pending run* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| Fraud (IEEE-CIS) | Decision Tree | Supervised | *Pending run* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| Fraud (IEEE-CIS) | Random Forest | Supervised | *Pending run* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| Fraud (IEEE-CIS) | XGBoost | Supervised | *Pending run* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| Fraud (IEEE-CIS) | Isolation Forest | Unsupervised | *Pending run* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| Credit (UCI 350) | Logistic Regression | Supervised | *Pending run* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| Credit (UCI 350) | Decision Tree | Supervised | *Pending run* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| Credit (UCI 350) | Random Forest | Supervised | *Pending run* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| Credit (UCI 350) | XGBoost | Supervised | *Pending run* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

See [reports/evaluation_report.md](reports/evaluation_report.md) for the full evaluation recording template.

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
