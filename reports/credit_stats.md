# CardShield Statistical Analysis Report (Phase 3)

> All statistics reflect real data when available. No metrics are fabricated.
> Statistical association does **not** prove causation.

## Credit Pipeline
- **Dataset:** UCI Default of Credit Card Clients (Dataset 350) (N = 30,000)
- **Target Rate (95% Wilson CI):** 22.1200% [21.6539%, 22.5932%]

### Hypothesis Tests (Holm-Bonferroni Adjusted)

| Feature / Metric | Primary Test | Raw p | Holm p | Effect Size | Reject H0 |
|---|---|---:|---:|---|---|
| `LIMIT_BAL` | Mann-Whitney U | 1.226e-189 | 7.353e-189 | r=-0.2356 (small) | True |
| `util_ratio` | Welch's t-test | 2.918e-49 | 1.167e-48 | r=0.1015 (small) | True |
| `PAY_AMT1` | Mann-Whitney U | 4.617e-170 | 2.308e-169 | r=-0.2226 (small) | True |
| `AGE` | Welch's t-test | 2.039e-02 | 2.039e-02 | r=0.0072 (negligible) | True |
| `pay0_group` | Chi-square | 0.000e+00 | 0.000e+00 | V=0.3698 (medium) | True |
| `EDUCATION_raw` | Chi-square | 1.233e-32 | 3.700e-32 | V=0.0738 (negligible) | True |
| `MARRIAGE_raw` | Chi-square | 8.826e-08 | 1.765e-07 | V=0.0345 (negligible) | True |
