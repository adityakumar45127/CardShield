# CardShield — Model Evaluation Report

> **Status:** Ready to populate with **real measured results** once you run the pipelines on the downloaded IEEE-CIS and UCI 350 datasets. Zero numbers are fabricated in this document.

---

## 1. Track A: Fraud Detection (IEEE-CIS, Chronological Split)

- **Source Artifact:** `reports/fraud_model_comparison.csv` & `models/fraud/fraud_metadata.json`
- **Split Sizes (Train / Val / Test):** *Populate from `fraud_metadata.json`*
- **Test Prevalence (Random PR-AUC Baseline):** *Populate from `fraud_metadata.json`*
- **Leakage Checks:**
  - `assert_no_temporal_leakage()` enforced on `TransactionDT`
  - `FraudTrainFittedAggregator` fitted strictly on `X_train`
  - Thresholds tuned strictly on `X_val` (both `f1` and `max_recall_at_fpr<=5%`)

### Model Summary
*Paste output table from `reports/fraud_model_comparison.csv` after running `python -m src.fraud_model`.*

### Error Analysis & Stability Notes
- **False Positives (FP):** Inspect `error_analysis_summary()` outputs for high-volume legitimate segments experiencing unnecessary alerts.
- **False Negatives (FN):** Inspect largest missed dollar amounts and missing identity/email patterns.
- **PSI Drift Check:** Record any features with `PSI >= 0.10` between chronological train and test splits from `06_model_explainability.ipynb`.

---

## 2. Track B: Credit Default Risk (UCI 350, Stratified Split)

- **Source Artifact:** `reports/credit_model_comparison.csv`, `reports/credit_fairness_audit.csv`, & `models/credit/credit_metadata.json`
- **Split Sizes (Train / Val / Test):** *Populate from `credit_metadata.json`*
- **Excluded Sensitive Attribute:** `SEX` (retained strictly for exploratory post-hoc fairness audit)

### Model Summary & Calibration
*Paste output table from `reports/credit_model_comparison.csv` and record pre- vs. post-sigmoid-calibration Brier score and ECE.*

### Exploratory Subgroup Fairness Notes
*Paste key observations from `reports/credit_fairness_audit.csv`. Note clearly that subgroup parity diagnostics are exploratory and NOT proof of fairness or legal compliance.*

---

## 3. Responsible AI Checklist
- [ ] Confirmed no unlabeled competition `test_*.csv` rows used in evaluation
- [ ] Confirmed Fraud and Credit datasets never joined
- [ ] Recorded limitations and non-causal SHAP interpretation notes
- [ ] Did not claim production lending readiness from public benchmark data
