# CardShield Statistical Analysis Report (Phase 3)

> All statistics reflect real data when available. No metrics are fabricated.
> Statistical association does **not** prove causation.

## Fraud Pipeline
- **Dataset:** IEEE-CIS Fraud Detection (Labeled Train Only) (N = 590,540)
- **Target Rate (95% Wilson CI):** 3.4990% [3.4524%, 3.5462%]

### Hypothesis Tests (Holm-Bonferroni Adjusted)

| Feature / Metric | Primary Test | Raw p | Holm p | Effect Size | Reject H0 |
|---|---|---:|---:|---|---|
| `TransactionAmt` | Mann-Whitney U | 2.259e-01 | 4.518e-01 | r=-0.0049 (negligible) | False |
| `log1p(TransactionAmt)` | Welch's t-test | 2.412e-01 | 4.518e-01 | r=-0.0049 (negligible) | False |
| `ProductCD` | Chi-square | 0.000e+00 | 0.000e+00 | V=0.1684 (small) | True |
| `card4` | Chi-square | 1.453e-78 | 4.358e-78 | V=0.025 (negligible) | True |
| `card6` | Chi-square | 0.000e+00 | 0.000e+00 | V=0.1005 (small) | True |
| `has_identity_record` | Chi-square | 0.000e+00 | 0.000e+00 | V=0.1345 (small) | True |
