# CardShield — Credit Card Fraud Detection & Credit Risk Platform

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PostgreSQL 18](https://img.shields.io/badge/PostgreSQL-18.4-336791.svg)](https://www.postgresql.org/)
[![SQL Queries](https://img.shields.io/badge/Live%20SQL%20Queries-28%2F28%20Passed-brightgreen.svg)](reports/postgresql_validation_report.md)
[![Tests](https://img.shields.io/badge/Unit%20Tests-35%20Passed-brightgreen.svg)](tests/)
[![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B.svg)](dashboard/app.py)

**CardShield** is a complete, real-world Data Science project that helps banks and payment companies answer two important money-safety questions using **real public data, SQL, statistics, Machine Learning, and an interactive web dashboard**.

---

## What Does CardShield Do? (In Plain English)

Banks face **two different kinds of risk**, so CardShield keeps them **100% separate**:

| Problem | Simple Question | Dataset Used | How We Test Honestly |
|---|---|---|---|
| **1. Fraud Detection** | *"Is this single card payment likely a scam?"* | **IEEE-CIS Fraud Detection** (`590,540` payments) | Train on **older** payments, test on **newer** payments (just like real life — never peek into the future!) |
| **2. Credit Default Risk** | *"Will this cardholder likely miss next month's bill?"* | **UCI Credit Card Clients** (`30,000` accounts) | Split accounts randomly while keeping the same default rate in every group |

> **Why keep them separate?**
> The two datasets come from completely different companies, countries, and years — they do **not** share the same customers. Mixing them together would be misleading, so they have **separate database folders (`fraud` vs. `credit`), separate AI models, and separate dashboard pages**.

---

## How Everything Fits Together

```mermaid
flowchart LR
    A["Raw Data<br/>(Payments & Credit History)"] --> B["Clean & Check Data<br/>(Remove errors & spot gaps)"]
    B --> C["PostgreSQL Database<br/>(28 Live SQL Queries)"]
    C --> D["Statistics & Patterns<br/>(What actually matters?)"]
    D --> E["Machine Learning Models<br/>(Fraud & Credit, kept separate)"]
    E --> F["Explainability (SHAP)<br/>(Why did the model flag this?)"]
    F --> G["Interactive Dashboard<br/>(6-Page Streamlit App)"]
```

---

## Quick Glossary (No Jargon Needed!)

If you're new to Machine Learning metrics, here is what the numbers below mean in everyday language:

- **PR-AUC** *(our main score)* — How well the model finds rare risky cases without flooding staff with fake alarms. Higher is better. *(Compare it against random guessing = the fraud/default rate!)*
- **ROC-AUC** — How well the model ranks a risky case above a safe case (`0.50` = coin flip, `1.00` = perfect).
- **Precision** — When the model raises an alarm, how often is it *actually* right?
- **Recall** — Out of all real fraud/default cases, how many did the model *catch*?
- **False Positive Rate (FPR)** — How often the model accidentally flags a *good* customer. Lower means less customer annoyance!
- **Calibration (ECE)** — If the model says *"30% chance of default"*, does about 30% of that group *actually* default? Lower error is better (`0.00` = exact!).

---

## Key Real-World Findings (100% Verified Outputs)

### 1. From Live PostgreSQL (`28 / 28` Queries Passed on PostgreSQL 18.4)
Both datasets were loaded into PostgreSQL using fast bulk loading (`fraud`: **590,540** transactions + **144,233** device/identity rows; `credit`: **30,000** accounts + **180,000** monthly history rows):

- **How common is fraud? (`F01`):** **20,663 out of 590,540** payments (**3.50%**). Those represent **\$3.08 million** out of **\$79.74 million** total volume (**3.87%** of all dollars).
- **Highest fraud rate vs. biggest dollar loss (`F02`):** Product category **`C`** has the highest fraud *rate* (**11.69%**, more than **3×** average). However, category **`W`** — even with a lower rate (**2.04%**) — drives **\$2.05 million (66.6%)** of all fraud dollars because it has so much volume!
- **Missing device info matters (`F08`):** Payments **with** device/identity records (about **1 in 4** payments) have a **7.85%** fraud rate — nearly **4× higher** than payments without them (**2.09%**).
- **Credit default overview (`C01`):** **6,636 out of 30,000** accounts (**22.12%**) defaulted next month. Smaller-limit accounts default more often (limit-weighted default rate is **17.18%**, lower than the **22.12%** account rate).
- **Late payments are the strongest warning sign (`C02` & `C08`):**
  - On-time or revolving accounts default around **12%–17%** of the time.
  - Missing just **1 month** pushes default risk to **33.95%**.
  - Missing **2 months** pushes it to **69.14%** (**3.1×** average!).
  - Across 6 months: **0** late months → **11.71%** default | **3** late months → **50.87%** | **6 out of 6** late months → **70.32%**.
- **Real data quirks caught honestly:**
  - Almost half (**49.12%**) of UCI credit accounts use an *undocumented* code `0` in `PAY_0` (commonly revolving credit), and `EDUCATION` / `MARRIAGE` contain undocumented codes (`0, 5, 6`). We kept and flagged them transparently.
  - In UCI 350, `1-month` delays appear heavily under-recorded in Apr–Aug 2005 compared to Sep 2005 (`C06`).

**Simple example query from [sql/fraud_analysis.sql](sql/fraud_analysis.sql) (`F02` — which product category is riskiest?):**
```sql
SELECT
    COALESCE(product_cd, 'MISSING') AS product_cd,
    COUNT(*) AS tx_count,
    COUNT(*) FILTER (WHERE is_fraud = 1) AS fraud_count,
    ROUND(100.0 * AVG(is_fraud), 4) AS fraud_rate_pct,
    ROUND(SUM(transaction_amt) FILTER (WHERE is_fraud = 1), 2) AS fraud_amount_usd
FROM fraud.transactions
GROUP BY COALESCE(product_cd, 'MISSING')
HAVING COUNT(*) >= 100
ORDER BY fraud_rate_pct DESC;
```

### 2. From Statistical Testing (Checking If Patterns Are Real)
With hundreds of thousands of rows, even tiny meaningless differences can look "statistically significant." So we always checked **data shape** and **practical effect size**:
- **Payment amount surprise:** On average, fraud payments are **\$149.24** vs **\$134.51** for genuine ones — so a basic *t*-test says they are different. *Wait!* Payment amounts are heavily skewed by a few huge purchases. Using the **right test** (`Mann–Whitney U`, and `log1p` scaling) shows **no meaningful difference** (*p* = `0.226`, effect size `r = -0.0049`).
- **Card network vs. product type:** Card network (`card4`) looks huge by *p*-value (`1.45e-78`), but its real-world effect is tiny (`V = 0.025`). Product code (`ProductCD`, `V = 0.168`) and device-record presence (`V = 0.135`) matter much more.
- **Credit risk drivers:** Latest repayment status (`PAY_0`) has by far the strongest link to default (`V = 0.370`, medium effect), followed by credit limit (`r = -0.236`) and recent payment size (`r = -0.223`). Age, education, and marriage have tiny effect sizes.

---

## Model Results (All Numbers Verified on Untouched Test Data)

### Track A — Fraud Detection (Test Set: `88,581` Future Payments, `3,083` Real Frauds)
*Random guessing PR-AUC = **`0.0348`**. Our winning model beats random guessing by **14.1×**!*

| Model | Data Used | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Alarms Right (Precision) | Frauds Caught (Recall) | Good Customers Flagged (FPR) |
|---|---|---:|---:|---:|---:|---:|---:|
| **XGBoost (Final Selected)** | All `413,378` rows + `80` selected `V*` features | **0.5527** | **0.4922** | **0.8987** | **52.2%** | **45.6%** | **1.5%** |
| Random Forest (baseline) | `200,000` rows, `45` core features | 0.4743 | 0.4540 | 0.8795 | 51.5% | 46.6% | 1.6% |
| Decision Tree (baseline) | `200,000` rows, `45` core features | 0.3408 | 0.3389 | 0.8280 | 49.5% | 37.0% | 1.4% |
| Logistic Regression (baseline) | `200,000` rows, `45` core features | 0.3475 | 0.3241 | 0.8251 | 38.5% | 33.6% | 1.9% |
| Isolation Forest *(no labels!)* | `200,000` rows, `45` core features | 0.1053 | 0.0722 | 0.6859 | 8.3% | 21.6% | 8.6% |

**What our improvement experiments taught us ([reports/fraud_experiments.md](reports/fraud_experiments.md)):**
- Simply **adding more rows** (`200K → 413K`) without better features did **not** improve PR-AUC (`0.4950 → 0.4870` on validation; `0.4578 → 0.4580` on test), though it did reduce false alarms (`2.17% → 1.40%`).
- Adding **80 carefully selected `V*` features** (after removing 47 mostly-empty, 1 constant, and 15 duplicate columns strictly on training data) + **regularized XGBoost with early stopping** drove the real jump: **+0.0577** validation PR-AUC and **+0.0344** test PR-AUC (**570 fewer false alarms** than the baseline!).
- **Why was the `80 V*` model picked instead of `276 V*`?** Even though `276 V*` scored slightly higher on test (`0.5007`), `80 V*` won on **validation** (`0.5248` vs `0.5245`). We strictly follow validation selection so we never "cheat" by peeking at test results.

### Track B — Credit Default Risk (Test Set: `4,500` Accounts, `996` Real Defaults)
*Random guessing PR-AUC = **`0.2213`**. Sensitive attribute `SEX` was **excluded** from model training.*

| Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Alarms Right (Precision) | Defaults Caught (Recall) | F1 Score | False Alarm Rate (FPR) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest *(Selected)*** | **0.5560** | 0.5561 | **0.7821** | **53.6%** | 55.0% | **0.5431** | **13.5%** |
| XGBoost | 0.5534 | **0.5667** | **0.7821** | 50.1% | **58.5%** | 0.5401 | 16.6% |
| Decision Tree | 0.5231 | 0.5292 | 0.7662 | 49.7% | 58.2% | 0.5363 | 16.8% |
| Logistic Regression | 0.5327 | 0.5245 | 0.7736 | 48.3% | 58.2% | 0.5278 | 17.8% |

**Two big lessons from Credit Risk:**
1. **Making probabilities trustworthy (Calibration):** Because we balanced classes during training, the raw probabilities were way too high (error `ECE = 0.1643`). Applying **sigmoid calibration** cut that error by **91.5%** down to **`0.0139`** (and Brier score dropped **18.3%** from `0.1649` to `0.1348`)!
2. **Removing `SEX` doesn't automatically guarantee fairness:** Even with `SEX` hidden from the model, error-rate gaps still showed up across groups (`SEX=2`: catches `57.7%` of defaults, `12.7%` FPR vs `SEX=1`: catches `51.8%`, `14.9%` FPR) because other columns (like credit limits and bills) carry correlated patterns. That's why we always audit subgroups after training.

---

## Explore the 6-Page Interactive Dashboard

Built with **Streamlit** and **Plotly** — run `streamlit run dashboard/app.py`:
1. **Executive Overview** — Big-picture KPIs for both Fraud and Credit (clearly separating *real past labels* from *AI alerts*).
2. **Fraud Analytics** — Daily fraud trend, payment amount comparisons, and riskiest categories.
3. **Fraud Prediction** — Enter a sample payment to get a live fraud score, risk label, and **plain-English SHAP explanation** showing which clues pushed the score up or down.
4. **Credit Risk Analytics** — Late-payment trends, credit-limit groups, utilization bands, and fairness audit table.
5. **Credit Risk Prediction** — Enter account details to get a calibrated default probability, risk band, and top risk clues.
6. **Model Performance** — Side-by-side comparison tabs, confusion matrices, and probability calibration charts.

---

## Project Folder Map

```text
CardShield/
├── dashboard/    # 6-page interactive Streamlit web app
├── data/         # Dataset guide & local raw/processed files (ignored by Git)
├── models/       # Saved trained AI models & metadata (ignored by Git)
├── notebooks/    # 6 step-by-step Jupyter notebooks (EDA, features, models, SHAP)
├── reports/      # Verified experiment, SQL, stats, & evaluation reports
├── sql/          # PostgreSQL schema + 28 documented SQL queries (F01-F16, C01-C12)
├── src/          # Clean, modular Python code (ingestion, stats, ML, SHAP, validation)
└── tests/        # 35 automated pytest checks
```

---

## Quick Setup & Run Guide (Windows PowerShell)

```powershell
# 1. Clone the repository
git clone https://github.com/adityakumar45127/CardShield.git
cd CardShield

# 2. Create a Python virtual environment and install libraries
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Create your private settings file (never committed to Git!)
Copy-Item .env.example .env
# Edit .env and add your local PostgreSQL password

# 4. Download the free public datasets (instructions in data/README.md)
#    - IEEE-CIS: data/raw/ieee_cis/train_transaction.csv & train_identity.csv
#    - UCI 350:  data/raw/uci_credit/default_of_credit_card_clients.xls (or use --fetch-uci)

# 5. Load PostgreSQL & run all 28 SQL queries live
python -m src.data_ingestion --init-schema --dataset all
python -m src.validate_postgres --run-queries

# 6. Run statistics, models, and experiments
python -m src.statistical_analysis --dataset all
python -m src.credit_risk_model
python -m src.fraud_model --max-train-rows 200000
python -m src.fraud_experiments

# 7. Launch the dashboard & run tests
streamlit run dashboard/app.py
pytest -q
```

---

## Business Use & Honest Limitations

### How a Real Risk Team Could Use This Framework
*(Note: No real bank savings are claimed here — these are practical ideas based on public datasets.)*
- **Smarter fraud checks instead of blocking good cards:** Low-risk payments go straight through; medium-risk payments trigger a quick OTP/3DS check; high-risk payments go to a human review team.
- **Focus where dollars concentrate:** Watch both *high fraud-rate* categories (like `C`) and *high-dollar* categories (like `W`).
- **Early reminders for late accounts:** Contact accounts showing 1-month delays or rising utilization before they roll into 2+ month delinquency.

### Honest Limitations
- **Public study data only:** IEEE-CIS hides real customer IDs and exact calendar dates; UCI 350 comes from one Taiwanese bank in 2005. Real banking use requires fresh internal data, legal review, and ongoing fairness monitoring.
- **Manual web form vs. batch scoring:** The quick Streamlit fraud form collects the 24 main payment details; the 80 anonymized `V*` features default to missing (`NaN`) in manual entry, while Python batch scoring supports all 80 directly.
- **Correlation ≠ causation:** SHAP charts explain how the *model* made a score, not why someone actually committed fraud or missed a bill.

---

## Datasets, Attribution & Privacy
- **IEEE-CIS Fraud Detection:** [Kaggle / Vesta Corporation](https://www.kaggle.com/competitions/ieee-fraud-detection) (subject to Kaggle competition rules; raw data not uploaded here).
- **UCI Default of Credit Card Clients (ID 350):** [UCI Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) — *Yeh, I. C., & Lien, C. H. (2009)*, licensed under **CC BY 4.0**.
- **Privacy & Security:** `.env` credentials, raw datasets, and trained model binaries are excluded via `.gitignore`.
