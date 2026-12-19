# CardShield — Model Evaluation Report

> **Status:** Ready to populate with **real measured results** once you run the pipelines on the downloaded IEEE-CIS and UCI 350 datasets. Zero numbers are fabricated in this document.

---

## 1. Track A: Fraud Detection (IEEE-CIS, Chronological Split)

- **Source Artifact:** `reports/fraud_model_comparison.csv` & `models/fraud/fraud_metadata.json`
- **Full Dataset (`train_transaction.csv` + `train_identity.csv`):** 590,540 transactions × 394 cols (`651.69 MB`) + 144,233 identity rows (`25.30 MB`, `24.42%` coverage, `0` orphans). `TransactionDT` spans **182.0 days** (strictly monotonic).
- **Split Sizes (Train / Val / Test):** Full chronological 70/15/15 = `413,378 / 88,581 / 88,581`. Training run used the **most recent 200,000 train rows** (`train_fraud_rate = 4.0125%`) with full untouched `88,581` val and `88,581` test splits.
- **Test Prevalence (Random PR-AUC Baseline):** `0.034804` (`3,083` actual fraud / `85,498` genuine).
- **Best Model (Selected by Validation PR-AUC):** `xgboost` (`val PR-AUC = 0.4946`, `test PR-AUC = 0.4557` — **13.1×** baseline).
- **Leakage Checks:**
  - `assert_no_temporal_leakage()` enforced on `TransactionDT`
  - `FraudTrainFittedAggregator` fitted strictly on `X_train`
  - Thresholds tuned strictly on `X_val` (both `f1` and `max_recall_at_fpr<=5%`)

### Caveat 1 Upgrade — Controlled Full-Row + `V1–V339` Experiments (`reports/fraud_experiments.md`)
- Full chronological split: **413,378 train / 88,581 val / 88,581 test** (`0` ID overlaps, strictly monotonic `TransactionDT`).
- Train-only `V1–V339` pruning: `339` → dropped `47` (`>80%` null), `1` (constant), `15` (`|r|>0.98`) → **`276` non-redundant features**.
- **Promoted Winner (`exp5_full_413k_tuned_xgb_earlystop`, `80` `V*` features, `best_iter=992`):**
  - Val PR-AUC: **`0.5527`** (**`+0.0577`** vs. `exp0` baseline `0.4950`)
  - Test PR-AUC: **`0.4922`** (**`+0.0344`** vs. `exp0` baseline `0.4578`, **`14.1×`** random baseline `0.0348`)
  - Test ROC-AUC: **`0.8987`**, Precision **`0.5219`**, Recall **`0.4557`**, F1 **`0.4866`**, FPR **`0.0151`** (`TP=1,405`, `FP=1,287`, `FN=1,678`, `TN=84,211`).
- Key negative result: **`exp1_full_413k_core` (more rows alone, no `V*`)** did **not** beat `exp0` on val PR-AUC (`0.4870` vs `0.4950`; test `0.4580` vs `0.4578`), though FPR improved (`0.0217 → 0.0140`). Meaningful PR-AUC gains came from **`V*` feature signal + regularization/early stopping**.
- `exp4` (all `276` pruned `V*`) scored highest on **test** (`0.5007`), yet `exp3` (`80` `V*`) narrowly beat it on **val** (`0.5248` vs `0.5245`); we strictly respected validation selection to avoid test peeking.

### Model Summary — Initial 200K Core Baseline (Untouched Chronological Test Set, N = 88,581)

| Model | Paradigm | Val PR-AUC | Val ROC-AUC | Test PR-AUC | Test ROC-AUC | Val F1 Thr | Precision | Recall | F1 | FPR | FNR | Brier | Ref Acc | TP | FP | FN | TN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `xgboost` | supervised | 0.4946 | 0.9043 | 0.4557 | 0.8906 | 0.78 | 0.4726 | 0.4554 | 0.4638 | 0.0183 | 0.5446 | 0.0774 | 0.9634 | 1,404 | 1,567 | 1,679 | 83,931 |
| `random_forest` | supervised | 0.4743 | 0.8877 | 0.4540 | 0.8795 | 0.65 | 0.5154 | 0.4661 | 0.4895 | 0.0158 | 0.5339 | 0.0815 | 0.9662 | 1,437 | 1,351 | 1,646 | 84,147 |
| `decision_tree` | supervised | 0.3408 | 0.8268 | 0.3389 | 0.8280 | 0.90 | 0.4950 | 0.3701 | 0.4235 | 0.0136 | 0.6299 | 0.1221 | 0.9649 | 1,141 | 1,164 | 1,942 | 84,334 |
| `logistic_regression` | supervised | 0.3475 | 0.8231 | 0.3241 | 0.8251 | 0.84 | 0.3846 | 0.3357 | 0.3585 | 0.0194 | 0.6643 | 0.1592 | 0.9582 | 1,035 | 1,656 | 2,048 | 83,842 |
| `isolation_forest` | unsupervised | 0.1053 | 0.7046 | 0.0722 | 0.6859 | 0.72 | 0.0833 | 0.2160 | 0.1203 | 0.0857 | 0.7840 | 0.1584 | 0.8900 | 666 | 7,327 | 2,417 | 78,171 |

### Operating-Point Comparison (XGBoost, Chronological Test)
- **F1-tuned (`threshold = 0.78`):** Precision `0.4726`, Recall `0.4554`, FPR `0.0183` (`1,567` false alerts).
- **Recall-focused (`val FPR <= 5%`, `threshold = 0.57`):** Recall jumps to **`0.6111`** (`1,884 / 3,083` fraud caught), Precision `0.2774`, FPR drifts slightly to **`0.0574`** (`4,907` false alerts) — concrete evidence of temporal threshold drift on future transactions.

### Error Analysis & Stability Notes
- **False Positives (FP):** Inspect `error_analysis_summary()` outputs for high-volume legitimate segments experiencing unnecessary alerts.
- **False Negatives (FN):** Inspect largest missed dollar amounts and missing identity/email patterns.
- **PSI Drift Check:** Record any features with `PSI >= 0.10` between chronological train and test splits from `06_model_explainability.ipynb`.

---

## 2. Track B: Credit Default Risk (UCI 350, Stratified Split)

- **Source Artifact:** `reports/credit_model_comparison.csv`, `reports/credit_fairness_audit.csv`, & `models/credit/credit_metadata.json`
- **Dataset:** 30,000 clients × 25 columns (`0` missing cells, `0` duplicates, `6,636` default / `23,364` non-default = **22.1200%** default rate; 95% Wilson CI `[21.6539%, 22.5932%]`). Undocumented codes confirmed: `EDUCATION: [0, 5, 6]`, `MARRIAGE: [0]`, `PAY_0..PAY_6: [-2, 0]`.
- **Split Sizes (Train / Val / Test):** `21,000 / 4,500 / 4,500` (`test_default_rate = 22.1333%` random PR-AUC baseline).
- **Best Model (Selected by Validation PR-AUC):** `random_forest` (`val PR-AUC = 0.5560`, `test PR-AUC = 0.5561`, `test ROC-AUC = 0.7821`).
- **Excluded Sensitive Attribute:** `SEX` (retained strictly for exploratory post-hoc fairness audit).

### Model Summary (Untouched Test Set, N = 4,500)

| Model | Val PR-AUC | Val ROC-AUC | Test PR-AUC | Test ROC-AUC | Val F1 Thr | Precision | Recall | F1 | FPR | FNR | Uncal Brier | Uncal ECE | Ref Acc | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random_forest` *(val best)* | 0.5560 | 0.7801 | 0.5561 | 0.7821 | 0.54 | 0.5362 | 0.5502 | 0.5431 | 0.1353 | 0.4498 | 0.1649 | 0.1643 | 0.7951 | 548 | 474 | 448 | 3,030 |
| `xgboost` | 0.5534 | 0.7791 | 0.5667 | 0.7821 | 0.54 | 0.5013 | 0.5853 | 0.5401 | 0.1655 | 0.4147 | 0.1726 | 0.1793 | 0.7793 | 583 | 580 | 413 | 2,924 |
| `logistic_regression` | 0.5327 | 0.7721 | 0.5245 | 0.7736 | 0.54 | 0.4825 | 0.5823 | 0.5278 | 0.1775 | 0.4177 | 0.1856 | 0.2129 | 0.7693 | 580 | 622 | 416 | 2,882 |
| `decision_tree` | 0.5231 | 0.7634 | 0.5292 | 0.7662 | 0.52 | 0.4970 | 0.5823 | 0.5363 | 0.1675 | 0.4177 | 0.1838 | 0.2014 | 0.7771 | 580 | 587 | 416 | 2,917 |

### Probability Calibration Impact (Selected `random_forest`, Test Set)
- **Uncalibrated (`class_weight='balanced_subsample'`):** Brier = `0.1649`, ECE = `0.1643`
- **Sigmoid Calibrated (`CalibratedClassifierCV`, `cv=3` on train only):** Brier = **`0.1348`** (**−18.3%**), ECE = **`0.0139`** (**−91.5%**)

### Exploratory Subgroup Fairness Notes (`reports/credit_fairness_audit.csv`, Test Set)
Even with `SEX` excluded from training, subgroup error-rate differences persist (reflecting correlated financial attributes):
- `SEX=2` (n=2,734): actual default `20.04%`, Recall/TPR `0.5766`, FPR `0.1272`, ROC-AUC `0.7991`
- `SEX=1` (n=1,766): actual default `25.37%`, Recall/TPR `0.5179`, FPR `0.1487`, ROC-AUC `0.7580`
- Undocumented small segments (`EDUCATION=4/5/6`, `MARRIAGE=0`, n ≤ 40) show high metric variance and must never be over-interpreted.
- *Disclaimer:* Exploratory diagnostic only — **not** proof of fairness or legal compliance.

---

## 3. Responsible AI Checklist
- [ ] Confirmed no unlabeled competition `test_*.csv` rows used in evaluation
- [ ] Confirmed Fraud and Credit datasets never joined
- [ ] Recorded limitations and non-causal SHAP interpretation notes
- [ ] Did not claim production lending readiness from public benchmark data
