# CardShield — Business Insights & Financial Risk Recommendations

> **Transparency Notice:** Recommendations below represent structured risk-analytics frameworks aligned to the CardShield SQL, statistical, ML, and SHAP pipelines. Populate exact segment rates and dollar exposure only after executing the scripts on real datasets. Any scenario formulas are **hypothetical** — not claims of realized bank savings.

---

## 1. Fraud Operations Recommendations (Track A — IEEE-CIS)

1. **Tiered Friction Instead of Hard Declines**
   - Use three risk bands calibrated from validation-set thresholds (`Low` → approve; `Medium` → step-up 3DS/OTP; `High` → manual review queue / temporary hold).
   - *Why:* Balances `FN` chargeback exposure against `FP` customer friction and abandonment.
2. **Focus Controls on Pareto-Concentrated Segments (`F02`, `F07`, `F15`)**
   - Prioritize dynamic rules and device-fingerprinting investment on the top `product_cd × card4` segments driving the largest share of gross fraud dollars (not merely the highest raw fraud rate on tiny segments).
3. **Treat Missingness as Channel Context (`F08`, `F16`)**
   - Monitor identity-coverage gaps (`has_identity_record`), missing `dist1`, and mismatched purchaser/recipient email domains (`F10`) as composite risk signals rather than dropping incomplete rows.
4. **Operationalize Time-Aware Monitoring & Drift Alerts (`F04`, PSI)**
   - Track 7-day rolling fraud rates and PSI across key numeric features. Sustained shifts (`PSI >= 0.25`) should trigger investigation into new attack campaigns or model retraining.
5. **Use Hypothetical Cost-Benefit Evaluation for Threshold Selection**
   - Illustrative formula (replace assumptions with institution-specific unit economics):
     `Net Value = (TP_USD × recovery_rate) − (FP_count × review_cost_USD) − (FP_USD × churn_loss_rate)`

---

## 2. Credit Portfolio Risk Recommendations (Track B — UCI 350)

1. **Early-Delinquency Intervention (`C02`, `C07`, `C08`)**
   - Accounts transitioning from current/revolving to `1 month delayed` or worsening across consecutive statements warrant proactive, empathetic repayment reminders before reaching severe `2+ month` delinquency.
2. **Monitor Liquidity Stress Ratios (`C04`, `C05`, `C12`)**
   - Pair high bill-to-limit utilization (`> 80%`) with low payment-to-bill coverage (`< 10%`) to identify revolving borrowers under cash-flow stress.
3. **Require Probability Calibration Before Provisioning Decisions**
   - Always verify reliability curves (`Brier score`, `ECE`) before using predicted probabilities for expected-loss modeling (`EL = PD × LGD × EAD`).
4. **Enforce Governance & Fairness Auditing (`C10`, `credit_fairness_audit.csv`)**
   - Never deploy a public benchmark model directly for underwriting. Audit undocumented category codes (`PAY_*` `-2, 0`; `EDUCATION` `0, 5, 6`), document demographic error-rate disparities, and maintain human review and adverse-action explanations (using interpretable baselines like Logistic Regression or validated SHAP summaries).
