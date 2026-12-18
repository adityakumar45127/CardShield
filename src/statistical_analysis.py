"""Phase 3: Statistical inference, assumption checks, and effect sizes for CardShield.

Implements reproducible hypothesis testing for BOTH independent datasets:
  - Dataset A (IEEE-CIS Fraud Detection): transaction-level tests
  - Dataset B (UCI Default of Credit Card Clients): account-level tests

Statistical principles enforced:
  1. Report confidence intervals (Wilson score CI for proportions; Welch CI for
     mean differences), NOT just point estimates or p-values.
  2. Inspect skewness and variance ratio before choosing parametric vs.
     non-parametric tests (Welch's t-test vs. Mann-Whitney U).
  3. Always pair p-values with effect sizes (Cohen's d, rank-biserial r,
     Cramer's V) because large N (e.g., 590k transactions) makes even tiny,
     practically meaningless differences statistically significant.
  4. Apply Holm-Bonferroni adjustment across families of hypothesis tests.
  5. Never claim correlation or association proves causation.

Usage:
    python -m src.statistical_analysis --dataset all
    python -m src.statistical_analysis --dataset credit --output-prefix reports/credit_stats
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    IEEE_TRAIN_IDENTITY,
    IEEE_TRAIN_TRANSACTION,
    REPORTS_DIR,
    UCI_CREDIT_CSV,
    UCI_CREDIT_XLS,
    configure_logging,
)

logger = configure_logging("cardshield.statistical_analysis")


def descriptive_summary(values: pd.Series, name: str = "metric") -> dict[str, Any]:
    """Compute robust descriptive statistics including spread and tail shape."""
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if clean.size == 0:
        return {"name": name, "n": 0, "status": "empty"}

    q25, median, q75, p95, p99 = np.percentile(clean, [25, 50, 75, 95, 99])
    skew = float(stats.skew(clean)) if clean.size >= 3 else 0.0
    kurt = float(stats.kurtosis(clean)) if clean.size >= 4 else 0.0
    return {
        "name": name,
        "n": int(clean.size),
        "missing_count": int(values.isna().sum()),
        "mean": round(float(np.mean(clean)), 4),
        "std": round(float(np.std(clean, ddof=1)), 4) if clean.size > 1 else 0.0,
        "min": round(float(np.min(clean)), 4),
        "p25": round(float(q25), 4),
        "median": round(float(median), 4),
        "p75": round(float(q75), 4),
        "iqr": round(float(q75 - q25), 4),
        "p95": round(float(p95), 4),
        "p99": round(float(p99), 4),
        "max": round(float(np.max(clean)), 4),
        "skewness": round(skew, 4),
        "excess_kurtosis": round(kurt, 4),
    }


def wilson_proportion_ci(
    successes: int, total: int, confidence: float = 0.95
) -> dict[str, float]:
    """Compute the Wilson score confidence interval for a binomial proportion.

    Preferred over the Wald interval for rare-event outcomes such as fraud rates.
    """
    if total <= 0:
        return {"proportion": 0.0, "ci_low": 0.0, "ci_high": 0.0, "confidence": confidence}
    if not (0 <= successes <= total):
        raise ValueError(f"successes ({successes}) must be between 0 and total ({total}).")

    z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    p_hat = successes / total
    denom = 1.0 + (z**2) / total
    center = (p_hat + (z**2) / (2.0 * total)) / denom
    half_width = (
        z * math.sqrt((p_hat * (1.0 - p_hat) + (z**2) / (4.0 * total)) / total)
    ) / denom
    return {
        "proportion": round(p_hat, 6),
        "ci_low": round(max(0.0, center - half_width), 6),
        "ci_high": round(min(1.0, center + half_width), 6),
        "confidence": confidence,
    }


def cohens_d_independent(group_a: np.ndarray, group_b: np.ndarray) -> float:
    """Compute pooled-SD Cohen's d (group_a minus group_b)."""
    n1, n2 = group_a.size, group_b.size
    if n1 < 2 or n2 < 2:
        return 0.0
    var1 = float(np.var(group_a, ddof=1))
    var2 = float(np.var(group_b, ddof=1))
    pooled_sd = math.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_sd == 0.0:
        return 0.0
    return float((np.mean(group_a) - np.mean(group_b)) / pooled_sd)


def rank_biserial_from_u(u_stat: float, n1: int, n2: int) -> float:
    """Compute rank-biserial correlation r from Mann-Whitney U statistic.

    Ranges from -1 to +1: positive values indicate group_a tends to exceed group_b.
    """
    denom = n1 * n2
    if denom == 0:
        return 0.0
    return float((2.0 * u_stat) / denom - 1.0)


def welch_mean_diff_ci(
    group_a: np.ndarray, group_b: np.ndarray, confidence: float = 0.95
) -> tuple[float, float]:
    """Compute Welch-Satterthwaite confidence interval for mean(a) - mean(b)."""
    n1, n2 = group_a.size, group_b.size
    if n1 < 2 or n2 < 2:
        diff = float(np.mean(group_a) - np.mean(group_b))
        return diff, diff
    v1 = float(np.var(group_a, ddof=1)) / n1
    v2 = float(np.var(group_b, ddof=1)) / n2
    se = math.sqrt(v1 + v2)
    if se == 0.0:
        diff = float(np.mean(group_a) - np.mean(group_b))
        return diff, diff
    df = (v1 + v2) ** 2 / ((v1**2) / (n1 - 1) + (v2**2) / (n2 - 1))
    t_crit = float(stats.t.ppf(1.0 - (1.0 - confidence) / 2.0, df=df))
    diff = float(np.mean(group_a) - np.mean(group_b))
    return diff - t_crit * se, diff + t_crit * se


def interpret_effect_size(metric: str, value: float) -> str:
    """Provide plain-language magnitude bands (rule-of-thumb benchmarks only)."""
    mag = abs(value)
    if metric == "cohens_d":
        if mag < 0.2:
            return "negligible"
        if mag < 0.5:
            return "small"
        if mag < 0.8:
            return "medium"
        return "large"
    if metric in {"rank_biserial_r", "cramers_v", "spearman_rho"}:
        if mag < 0.1:
            return "negligible"
        if mag < 0.3:
            return "small"
        if mag < 0.5:
            return "medium"
        return "large"
    return "unspecified"


def compare_two_numeric_groups(
    group_a: pd.Series,
    group_b: pd.Series,
    label_a: str,
    label_b: str,
    metric_name: str,
    alpha: float = 0.05,
    skew_threshold: float = 1.0,
) -> dict[str, Any]:
    """Compare a numeric metric between two independent groups with assumption checks.

    Runs both Welch's t-test and Mann-Whitney U test, recommending the primary
    test based on observed absolute skewness.
    """
    a = pd.to_numeric(group_a, errors="coerce").dropna().to_numpy(dtype=float)
    b = pd.to_numeric(group_b, errors="coerce").dropna().to_numpy(dtype=float)
    if a.size < 2 or b.size < 2:
        raise ValueError(f"Insufficient sample size to compare {metric_name}.")

    skew_a = float(stats.skew(a)) if a.size >= 3 else 0.0
    skew_b = float(stats.skew(b)) if b.size >= 3 else 0.0
    var_a = float(np.var(a, ddof=1))
    var_b = float(np.var(b, ddof=1))
    var_ratio = max(var_a, var_b) / min(var_a, var_b) if min(var_a, var_b) > 0 else float("inf")

    t_stat, t_pval = stats.ttest_ind(a, b, equal_var=False)
    u_stat, u_pval = stats.mannwhitneyu(a, b, alternative="two-sided")

    d_val = cohens_d_independent(a, b)
    rb_r = rank_biserial_from_u(float(u_stat), a.size, b.size)
    ci_low, ci_high = welch_mean_diff_ci(a, b, confidence=1.0 - alpha)

    heavily_skewed = max(abs(skew_a), abs(skew_b)) >= skew_threshold
    recommended = "Mann-Whitney U" if heavily_skewed else "Welch's t-test"
    primary_pval = float(u_pval) if heavily_skewed else float(t_pval)

    return {
        "test_family": "two_group_numeric",
        "metric": metric_name,
        "group_a": label_a,
        "group_b": label_b,
        "null_hypothesis": f"The distribution/mean of {metric_name} is the same for {label_a} and {label_b}.",
        "alt_hypothesis": f"The distribution/mean of {metric_name} differs between {label_a} and {label_b}.",
        "sample_sizes": {label_a: int(a.size), label_b: int(b.size)},
        "means": {label_a: round(float(np.mean(a)), 4), label_b: round(float(np.mean(b)), 4)},
        "medians": {label_a: round(float(np.median(a)), 4), label_b: round(float(np.median(b)), 4)},
        "mean_diff_a_minus_b": round(float(np.mean(a) - np.mean(b)), 4),
        "mean_diff_95pct_welch_ci": [round(ci_low, 4), round(ci_high, 4)],
        "assumptions": {
            f"skewness_{label_a}": round(skew_a, 4),
            f"skewness_{label_b}": round(skew_b, 4),
            "variance_ratio": round(var_ratio, 4) if math.isfinite(var_ratio) else "inf",
            "heavily_skewed": heavily_skewed,
        },
        "recommended_primary_test": recommended,
        "welch_t_test": {"statistic": round(float(t_stat), 4), "p_value": float(t_pval)},
        "mann_whitney_u": {"statistic": round(float(u_stat), 2), "p_value": float(u_pval)},
        "effect_sizes": {
            "cohens_d": round(d_val, 4),
            "cohens_d_magnitude": interpret_effect_size("cohens_d", d_val),
            "rank_biserial_r": round(rb_r, 4),
            "rank_biserial_magnitude": interpret_effect_size("rank_biserial_r", rb_r),
        },
        "p_value_primary": primary_pval,
        "reject_h0_unadjusted": bool(primary_pval < alpha),
        "causation_note": "Statistical difference indicates association only, not causation.",
    }


def chi_square_independence_test(
    series_cat: pd.Series,
    series_target: pd.Series,
    feature_name: str,
    target_name: str,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run Chi-square test of independence with expected-count check and Cramer's V."""
    valid = pd.DataFrame({"cat": series_cat.fillna("MISSING").astype(str), "target": series_target})
    valid = valid.dropna(subset=["target"])
    contingency = pd.crosstab(valid["cat"], valid["target"])
    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        raise ValueError(f"Contingency table for {feature_name} must be at least 2x2.")

    chi2, p_val, dof, expected = stats.chi2_contingency(contingency)
    n = int(contingency.to_numpy().sum())
    min_expected = float(np.min(expected))
    pct_cells_lt5 = float(np.mean(expected < 5.0) * 100.0)
    k = min(contingency.shape) - 1
    cramers_v = math.sqrt((chi2 / n) / k) if n > 0 and k > 0 else 0.0

    # Bias-corrected Cramer's V (Bergsma 2013)
    r_dim, c_dim = contingency.shape
    phi2 = chi2 / n
    phi2_corr = max(0.0, phi2 - ((c_dim - 1) * (r_dim - 1)) / max(1, n - 1))
    r_corr = r_dim - ((r_dim - 1) ** 2) / max(1, n - 1)
    c_corr = c_dim - ((c_dim - 1) ** 2) / max(1, n - 1)
    denom_corr = min(r_corr - 1, c_corr - 1)
    cramers_v_corr = math.sqrt(phi2_corr / denom_corr) if denom_corr > 0 else 0.0

    return {
        "test_family": "categorical_independence",
        "feature": feature_name,
        "target": target_name,
        "null_hypothesis": f"{feature_name} and {target_name} are statistically independent.",
        "alt_hypothesis": f"{feature_name} and {target_name} are associated (not independent).",
        "table_shape": [int(contingency.shape[0]), int(contingency.shape[1])],
        "n_observations": n,
        "chi2_statistic": round(float(chi2), 4),
        "degrees_of_freedom": int(dof),
        "p_value_primary": float(p_val),
        "reject_h0_unadjusted": bool(p_val < alpha),
        "assumptions": {
            "min_expected_count": round(min_expected, 2),
            "pct_cells_expected_lt_5": round(pct_cells_lt5, 2),
            "chi2_assumption_ok": bool(min_expected >= 1.0 and pct_cells_lt5 <= 20.0),
        },
        "effect_sizes": {
            "cramers_v": round(cramers_v, 4),
            "cramers_v_bias_corrected": round(cramers_v_corr, 4),
            "magnitude": interpret_effect_size("cramers_v", cramers_v),
        },
        "causation_note": "Chi-square measures association, not causation.",
    }


def holm_bonferroni_adjust(p_values: list[float], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Apply Holm-Bonferroni step-down adjustment for multiple hypothesis testing."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        factor = m - rank
        val = min(1.0, p_val * factor)
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return [
        {
            "raw_p_value": float(p_values[i]),
            "holm_adjusted_p": float(adjusted[i]),
            "reject_h0_holm": bool(adjusted[i] < alpha),
        }
        for i in range(m)
    ]


def compute_correlations(
    df: pd.DataFrame, target_col: str, numeric_cols: list[str]
) -> list[dict[str, Any]]:
    """Compute Pearson and Spearman correlations against a binary/numeric target."""
    results: list[dict[str, Any]] = []
    for col in numeric_cols:
        if col not in df.columns or col == target_col:
            continue
        pair = df[[col, target_col]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(pair) < 5 or pair[col].nunique() < 2:
            continue
        pearson_r, pearson_p = stats.pearsonr(pair[col], pair[target_col])
        spearman_rho, spearman_p = stats.spearmanr(pair[col], pair[target_col])
        results.append(
            {
                "feature": col,
                "n_pairs": int(len(pair)),
                "pearson_r": round(float(pearson_r), 4),
                "pearson_p": float(pearson_p),
                "spearman_rho": round(float(spearman_rho), 4),
                "spearman_p": float(spearman_p),
                "spearman_magnitude": interpret_effect_size("spearman_rho", float(spearman_rho)),
            }
        )
    results.sort(key=lambda item: abs(item["spearman_rho"]), reverse=True)
    return results


def _attach_holm(tests: list[dict[str, Any]], alpha: float = 0.05) -> list[dict[str, Any]]:
    adj = holm_bonferroni_adjust([t["p_value_primary"] for t in tests], alpha=alpha)
    for test_res, adj_res in zip(tests, adj):
        test_res["holm_bonferroni"] = adj_res
    return tests


def analyze_fraud_dataset(
    tx_path: Path = IEEE_TRAIN_TRANSACTION, id_path: Path = IEEE_TRAIN_IDENTITY
) -> dict[str, Any]:
    """Run Phase 3 statistical analysis on IEEE-CIS labeled training data."""
    if not tx_path.exists():
        return {"status": "missing", "message": f"File not found: {tx_path}"}

    cols = [
        "TransactionID", "isFraud", "TransactionDT", "TransactionAmt",
        "ProductCD", "card4", "card6", "dist1", "P_emaildomain", "R_emaildomain",
    ]
    logger.info("Loading core columns from %s for statistical analysis...", tx_path.name)
    df = pd.read_csv(tx_path, usecols=cols, low_memory=False)
    if id_path.exists():
        id_ids = set(pd.read_csv(id_path, usecols=["TransactionID"])["TransactionID"].tolist())
        df["has_identity_record"] = df["TransactionID"].isin(id_ids).map({True: "Yes", False: "No"})

    fraud_n = int(df["isFraud"].sum())
    total_n = int(len(df))
    fraud_amt = df.loc[df["isFraud"] == 1, "TransactionAmt"]
    gen_amt = df.loc[df["isFraud"] == 0, "TransactionAmt"]

    tests: list[dict[str, Any]] = [
        compare_two_numeric_groups(fraud_amt, gen_amt, "Fraud", "Genuine", "TransactionAmt"),
        compare_two_numeric_groups(
            np.log1p(fraud_amt), np.log1p(gen_amt), "Fraud", "Genuine", "log1p(TransactionAmt)"
        ),
    ]
    for cat_col in ["ProductCD", "card4", "card6"]:
        tests.append(chi_square_independence_test(df[cat_col], df["isFraud"], cat_col, "isFraud"))
    if "has_identity_record" in df.columns:
        tests.append(
            chi_square_independence_test(
                df["has_identity_record"], df["isFraud"], "has_identity_record", "isFraud"
            )
        )
    tests = _attach_holm(tests)

    return {
        "status": "ok",
        "dataset": "IEEE-CIS Fraud Detection (Labeled Train Only)",
        "n_rows": total_n,
        "fraud_rate_wilson_95ci": wilson_proportion_ci(fraud_n, total_n),
        "descriptive_transaction_amt_all": descriptive_summary(df["TransactionAmt"], "TransactionAmt_all"),
        "descriptive_transaction_amt_fraud": descriptive_summary(fraud_amt, "TransactionAmt_fraud"),
        "descriptive_transaction_amt_genuine": descriptive_summary(gen_amt, "TransactionAmt_genuine"),
        "hypothesis_tests": tests,
        "correlations_vs_target": compute_correlations(
            df, "isFraud", ["TransactionAmt", "TransactionDT", "dist1"]
        ),
    }


def analyze_credit_dataset(
    xls_path: Path = UCI_CREDIT_XLS, csv_path: Path = UCI_CREDIT_CSV
) -> dict[str, Any]:
    """Run Phase 3 statistical analysis on UCI Default of Credit Card Clients."""
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    elif xls_path.exists():
        df = pd.read_excel(xls_path, header=1)
    else:
        return {"status": "missing", "message": f"Files not found: {csv_path} or {xls_path}"}

    df.columns = [str(c).strip() for c in df.columns]
    if "PAY_1" in df.columns and "PAY_0" not in df.columns:
        df = df.rename(columns={"PAY_1": "PAY_0"})
    target_col = next(c for c in df.columns if "default" in c.lower())
    df["util_ratio"] = np.where(df["LIMIT_BAL"] > 0, df["BILL_AMT1"] / df["LIMIT_BAL"], np.nan)
    df["pay0_group"] = df["PAY_0"].apply(lambda x: "Delay >= 1m" if x >= 1 else f"Code {x}")

    default_n = int(df[target_col].sum())
    total_n = int(len(df))
    d1 = df[df[target_col] == 1]
    d0 = df[df[target_col] == 0]

    tests: list[dict[str, Any]] = [
        compare_two_numeric_groups(d1["LIMIT_BAL"], d0["LIMIT_BAL"], "Default", "Non-Default", "LIMIT_BAL"),
        compare_two_numeric_groups(d1["util_ratio"], d0["util_ratio"], "Default", "Non-Default", "util_ratio"),
        compare_two_numeric_groups(d1["PAY_AMT1"], d0["PAY_AMT1"], "Default", "Non-Default", "PAY_AMT1"),
        compare_two_numeric_groups(d1["AGE"], d0["AGE"], "Default", "Non-Default", "AGE"),
        chi_square_independence_test(df["pay0_group"], df[target_col], "pay0_group", target_col),
        chi_square_independence_test(df["EDUCATION"], df[target_col], "EDUCATION_raw", target_col),
        chi_square_independence_test(df["MARRIAGE"], df[target_col], "MARRIAGE_raw", target_col),
    ]
    tests = _attach_holm(tests)

    corr_cols = [
        "LIMIT_BAL", "AGE", "PAY_0", "PAY_2", "PAY_3",
        "BILL_AMT1", "PAY_AMT1", "util_ratio",
    ]
    return {
        "status": "ok",
        "dataset": "UCI Default of Credit Card Clients (Dataset 350)",
        "n_rows": total_n,
        "default_rate_wilson_95ci": wilson_proportion_ci(default_n, total_n),
        "descriptive_limit_bal": descriptive_summary(df["LIMIT_BAL"], "LIMIT_BAL"),
        "descriptive_bill_amt1": descriptive_summary(df["BILL_AMT1"], "BILL_AMT1"),
        "descriptive_pay_amt1": descriptive_summary(df["PAY_AMT1"], "PAY_AMT1"),
        "hypothesis_tests": tests,
        "correlations_vs_target": compute_correlations(df, target_col, corr_cols),
    }


def render_markdown_report(results: dict[str, Any]) -> str:
    """Format real statistical test outputs into a concise Markdown report."""
    lines = [
        "# CardShield Statistical Analysis Report (Phase 3)",
        "",
        "> All statistics reflect real data when available. No metrics are fabricated.",
        "> Statistical association does **not** prove causation.",
        "",
    ]
    for key in ("fraud", "credit"):
        if key not in results:
            continue
        block = results[key]
        lines.append(f"## {key.title()} Pipeline")
        if block.get("status") != "ok":
            lines.append(f"- Status: `{block.get('status')}` — {block.get('message', '')}")
            lines.append("")
            continue
        lines.append(f"- **Dataset:** {block['dataset']} (N = {block['n_rows']:,})")
        ci_key = "fraud_rate_wilson_95ci" if key == "fraud" else "default_rate_wilson_95ci"
        ci = block[ci_key]
        lines.append(
            f"- **Target Rate (95% Wilson CI):** {ci['proportion']*100:.4f}% "
            f"[{ci['ci_low']*100:.4f}%, {ci['ci_high']*100:.4f}%]"
        )
        lines.append("")
        lines.append("### Hypothesis Tests (Holm-Bonferroni Adjusted)")
        lines.append("")
        lines.append("| Feature / Metric | Primary Test | Raw p | Holm p | Effect Size | Reject H0 |")
        lines.append("|---|---|---:|---:|---|---|")
        for t in block["hypothesis_tests"]:
            label = t.get("metric") or t.get("feature")
            test_name = t.get("recommended_primary_test", "Chi-square")
            eff = (
                f"r={t['effect_sizes']['rank_biserial_r']} ({t['effect_sizes']['rank_biserial_magnitude']})"
                if "rank_biserial_r" in t["effect_sizes"]
                else f"V={t['effect_sizes']['cramers_v']} ({t['effect_sizes']['magnitude']})"
            )
            hb = t["holm_bonferroni"]
            lines.append(
                f"| `{label}` | {test_name} | {hb['raw_p_value']:.3e} | "
                f"{hb['holm_adjusted_p']:.3e} | {eff} | {hb['reject_h0_holm']} |"
            )
        lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CardShield Phase 3 statistical tests.")
    parser.add_argument("--dataset", choices=["fraud", "credit", "all"], default="all")
    parser.add_argument("--output-prefix", type=Path, default=REPORTS_DIR / "statistical_analysis_report")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results: dict[str, Any] = {}
    if args.dataset in {"fraud", "all"}:
        results["fraud"] = analyze_fraud_dataset()
    if args.dataset in {"credit", "all"}:
        results["credit"] = analyze_credit_dataset()

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = args.output_prefix.with_suffix(".json")
    md_path = args.output_prefix.with_suffix(".md")
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(results), encoding="utf-8")
    logger.info("Saved statistical reports to %s and %s", json_path, md_path)


if __name__ == "__main__":
    main()
