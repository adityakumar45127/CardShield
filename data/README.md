# CardShield Datasets Guide

> **Critical Methodological Rule:** Dataset A (transaction fraud) and Dataset B (credit default risk) come from **different institutions, countries, time periods, and populations**. They have **no shared customer identifier** and must **never be joined**. CardShield treats them as two independent analytical and modeling pipelines.

---

## Dataset A: IEEE-CIS Fraud Detection

- **Source:** [Kaggle — IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection)
- **Provider:** Vesta Corporation (e-commerce payment transactions)
- **Terms / License:** Subject to the **Kaggle competition rules** (accept rules on Kaggle before downloading; do **not** redistribute raw files in GitHub).
- **Purpose in CardShield:** Transaction-level fraud detection (`isFraud`).

### Expected Files (place inside `data/raw/ieee_cis/`)

| File | Approx. Uncompressed Size | Rows | Columns | Used for Evaluation? |
|---|---:|---:|---:|---|
| `train_transaction.csv` | ~535–550 MB | 590,540 | 394 | Yes (labeled) |
| `train_identity.csv` | ~30–33 MB | 144,233 | 41 | Yes (left-joined to train transactions) |
| `test_transaction.csv` | ~500+ MB | Unlabeled | 393 | **No** (no `isFraud` label) |
| `test_identity.csv` | ~25+ MB | Unlabeled | 40 | **No** (no `isFraud` label) |

> Only `train_transaction.csv` and `train_identity.csv` are **required** for CardShield. We create our own **chronological train / validation / test splits** strictly from the labeled training files ordered by `TransactionDT`. Do not use the unlabeled competition test files to report performance metrics.

### Schema Overview

**`train_transaction.csv` (394 columns):**
- `TransactionID`: Unique transaction primary key (join key to identity table).
- `isFraud`: Binary target (`0` = genuine, `1` = fraudulent).
- `TransactionDT`: Timedelta (in seconds) from a hidden reference point — **not** an absolute calendar timestamp.
- `TransactionAmt`: Transaction payment amount (USD).
- `ProductCD`: Product code category.
- `card1` – `card6`: Masked payment card attributes (issuer, type, category, etc.). **Note:** There is no official guaranteed unique `customer_id`.
- `addr1`, `addr2`: Masked billing address region and country codes.
- `dist1`, `dist2`: Masked distance metrics.
- `P_emaildomain`, `R_emaildomain`: Purchaser and recipient email domains.
- `C1` – `C14`: Counting features (e.g., counts of associated addresses/cards/entities; exact definitions masked).
- `D1` – `D15`: Timedelta features (e.g., days between previous transactions; exact definitions masked).
- `M1` – `M9`: Match flags (e.g., card name vs. billing address match).
- `V1` – `V339`: Vesta-engineered anonymized numeric features (high missingness in many columns).

**`train_identity.csv` (41 columns):**
- `TransactionID`: Foreign key referencing `train_transaction.csv` (subset of transactions only).
- `id_01` – `id_11`: Numeric identity/network indicators.
- `id_12` – `id_38`: Categorical identity/device indicators (e.g., OS, browser, screen resolution).
- `DeviceType`: Device category (e.g., `desktop`, `mobile`).
- `DeviceInfo`: Device/hardware descriptor string.

### How to Download (Free)
1. Create a free Kaggle account and accept the rules at https://www.kaggle.com/competitions/ieee-fraud-detection/rules.
2. Download `train_transaction.csv.zip` and `train_identity.csv.zip` directly from the Data tab (or using the Kaggle CLI: `kaggle competitions download -c ieee-fraud-detection -f train_transaction.csv -p data/raw/ieee_cis`).
3. Extract the CSV files into `data/raw/ieee_cis/`.

---

## Dataset B: UCI Default of Credit Card Clients

- **Source:** [UCI Machine Learning Repository — Dataset 350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
- **Original Citation:** Yeh, I. C., & Lien, C. H. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients.* Expert Systems with Applications, 36(2), 2473–2480.
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**) — credit/attribution required.
- **Purpose in CardShield:** Customer-level credit default risk prediction (`default.payment.next.month`).

### Expected File (place inside `data/raw/uci_credit/`)

| File | Approx. Size | Rows | Columns |
|---|---:|---:|---:|
| `default_of_credit_card_clients.xls` (or `.csv`) | ~5 MB (`.xls`) / ~2.8 MB (`.csv`) | 30,000 | 25 (incl. `ID` + 23 features + target) |

### Schema Overview
- `ID`: Client record identifier (within Dataset B only).
- `LIMIT_BAL` (`X1`): Amount of given credit (NT dollar), individual + family/supplementary.
- `SEX` (`X2`): Gender (`1` = male, `2` = female). *Sensitive attribute — use thoughtfully and evaluate in fairness diagnostics.*
- `EDUCATION` (`X3`): `1` = graduate school, `2` = university, `3` = high school, `4` = others. *(Inspect raw data for undocumented codes such as `0`, `5`, `6`!)*
- `MARRIAGE` (`X4`): `1` = married, `2` = single, `3` = others. *(Inspect raw data for undocumented code `0`!)*
- `AGE` (`X5`): Age in years.
- `PAY_0` (sometimes renamed `PAY_1`), `PAY_2` – `PAY_6` (`X6` – `X11`): Monthly repayment status from Sep 2005 back to Apr 2005 (`-1` = pay duly, `1..9` = payment delay for 1..9+ months). *(Inspect raw data for undocumented codes `-2` and `0`!)*
- `BILL_AMT1` – `BILL_AMT6` (`X12` – `X17`): Monthly bill statement amounts in NT dollars (Sep → Apr 2005).
- `PAY_AMT1` – `PAY_AMT6` (`X18` – `X23`): Monthly previous payment amounts in NT dollars (Sep → Apr 2005).
- `default payment next month` (often normalized to `default_payment_next_month`): Binary target (`1` = default, `0` = no default).

### How to Download (Free)
- **Option 1 (Browser):** Visit the UCI page above, click **Download**, extract the `.xls` file, and save it as `data/raw/uci_credit/default_of_credit_card_clients.xls` (or export to CSV as `default_of_credit_card_clients.csv`).
- **Option 2 (Python `ucimlrepo`):** We will also provide an automated ingestion script in Phase 2 (`src/data_ingestion.py`) using `ucimlrepo.fetch_ucirepo(id=350)` or reading the local file.

---

## Reproducibility Note

Neither dataset is committed to Git. All raw files belong inside `data/raw/`, which is excluded by `.gitignore`.
