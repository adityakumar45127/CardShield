# CardShield — Caveat 1: Fraud Model Improvement Experiments

- **Full dataset screened:** `590,540` rows (`core DF = 88.9 MB` as `float32`, `339` `V*` screened in low-RAM batches)
- **Chronological split:** Train `413,378` / Val `88,581` / Test `88,581` (ID overlaps: `0`)
- **Train-only `V1–V339` pruning:** `339` → dropped `47` (`>80%` null), `1` (constant), `15` (`|r|>0.98`) → **`276` non-redundant features**
- **Winner (by Val PR-AUC):** `exp5_full_413k_tuned_xgb_earlystop` (`ΔVal PR-AUC = +0.0577`, `ΔTest PR-AUC = +0.0344`, promoted: `True`)

| Experiment | Train Rows | Raw Feats | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Thr | Precision | Recall | F1 | FPR | Fit (s) | RSS After (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `exp0_baseline_200k_core` | 200,000 | 45 | 0.4950 | 0.4578 | 0.8899 | 0.75 | 0.4405 | 0.4742 | 0.4567 | 0.0217 | 10.2 | 481.9 |
| `exp1_full_413k_core` | 413,378 | 45 | 0.4870 | 0.4580 | 0.8888 | 0.82 | 0.5248 | 0.4295 | 0.4724 | 0.0140 | 19.5 | 470.3 |
| `exp2_full_413k_core_plus_v40` | 413,378 | 85 | 0.5151 | 0.4749 | 0.8880 | 0.84 | 0.5750 | 0.4239 | 0.4881 | 0.0113 | 30.4 | 966.5 |
| `exp3_full_413k_core_plus_v80` | 413,378 | 125 | 0.5248 | 0.4814 | 0.8951 | 0.85 | 0.6030 | 0.4074 | 0.4863 | 0.0097 | 32.1 | 562.3 |
| `exp4_full_413k_core_plus_v_pruned` | 413,378 | 321 | 0.5245 | 0.5007 | 0.9012 | 0.82 | 0.5649 | 0.4337 | 0.4906 | 0.0120 | 47.2 | 45.0 |
| `exp5_full_413k_tuned_xgb_earlystop` | 413,378 | 125 | 0.5527 | 0.4922 | 0.8987 | 0.77 | 0.5219 | 0.4557 | 0.4866 | 0.0151 | 198.8 | 592.4 |
| `exp6_full_413k_random_forest` | 413,378 | 125 | 0.4756 | 0.4729 | 0.8798 | 0.70 | 0.5531 | 0.4327 | 0.4855 | 0.0126 | 73.8 | 628.6 |
