"""Unit tests for Phase 3 statistical analysis functions and EDA notebook validity.

Uses small synthetic numpy/pandas arrays strictly to verify statistical math
(NOT real dataset findings or reported results).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT
from src.statistical_analysis import (
    chi_square_independence_test,
    compare_two_numeric_groups,
    compute_correlations,
    descriptive_summary,
    holm_bonferroni_adjust,
    wilson_proportion_ci,
)


def test_wilson_proportion_ci_rare_event() -> None:
    """Wilson CI must stay bounded in [0, 1] and bracket the sample proportion."""
    ci = wilson_proportion_ci(successes=35, total=1000, confidence=0.95)
    assert 0.0 <= ci["ci_low"] < ci["proportion"] < ci["ci_high"] <= 1.0
    assert ci["proportion"] == 0.035

    zero_ci = wilson_proportion_ci(successes=0, total=100)
    assert zero_ci["ci_low"] == 0.0
    assert zero_ci["ci_high"] > 0.0


def test_descriptive_summary_handles_missing_and_skew() -> None:
    """Descriptive summary reports missing count, median, IQR, and positive skew."""
    s = pd.Series([1.0, 2.0, 2.0, 3.0, 100.0, np.nan])
    res = descriptive_summary(s, name="skewed")
    assert res["n"] == 5
    assert res["missing_count"] == 1
    assert res["median"] == 2.0
    assert res["skewness"] > 1.0


def test_compare_two_numeric_groups_selects_test_by_skewness() -> None:
    """Skewed samples should recommend Mann-Whitney U; symmetric samples Welch's t."""
    rng = np.random.default_rng(42)
    sym_a = pd.Series(rng.normal(10.0, 2.0, size=200))
    sym_b = pd.Series(rng.normal(12.0, 2.0, size=200))
    res_sym = compare_two_numeric_groups(sym_a, sym_b, "A", "B", "symmetric")
    assert res_sym["recommended_primary_test"] == "Welch's t-test"
    assert res_sym["reject_h0_unadjusted"] is True
    assert res_sym["effect_sizes"]["cohens_d"] < -0.5

    skew_a = pd.Series(rng.lognormal(2.0, 1.5, size=200))
    skew_b = pd.Series(rng.lognormal(1.0, 1.5, size=200))
    res_skew = compare_two_numeric_groups(skew_a, skew_b, "A", "B", "skewed")
    assert res_skew["recommended_primary_test"] == "Mann-Whitney U"
    assert "rank_biserial_r" in res_skew["effect_sizes"]


def test_chi_square_and_cramers_v() -> None:
    """Chi-square detects strong categorical dependence and bounds Cramer's V in [0, 1]."""
    cat = pd.Series(["High"] * 50 + ["Low"] * 50)
    target = pd.Series([1] * 40 + [0] * 10 + [1] * 5 + [0] * 45)
    res = chi_square_independence_test(cat, target, "tier", "outcome")
    assert res["reject_h0_unadjusted"] is True
    assert res["assumptions"]["chi2_assumption_ok"] is True
    assert 0.5 < res["effect_sizes"]["cramers_v"] <= 1.0


def test_holm_bonferroni_monotonicity() -> None:
    """Adjusted p-values must be >= raw p-values and <= 1.0."""
    raw = [0.001, 0.02, 0.04, 0.50]
    adj = holm_bonferroni_adjust(raw, alpha=0.05)
    assert len(adj) == 4
    for r, a in zip(raw, adj):
        assert r <= a["holm_adjusted_p"] <= 1.0
    assert adj[0]["reject_h0_holm"] is True
    assert adj[3]["reject_h0_holm"] is False


def test_compute_correlations_sorted_by_magnitude() -> None:
    """Correlations list should sort strongest Spearman association first."""
    df = pd.DataFrame(
        {
            "strong": [0, 1, 2, 3, 4, 5, 6, 7],
            "weak": [1, 0, 1, 0, 1, 0, 0, 1],
            "target": [0, 0, 0, 0, 1, 1, 1, 1],
        }
    )
    corrs = compute_correlations(df, "target", ["weak", "strong"])
    assert corrs[0]["feature"] == "strong"
    assert abs(corrs[0]["spearman_rho"]) > abs(corrs[1]["spearman_rho"])


def test_phase3_notebooks_valid_json() -> None:
    """Both Phase 3 EDA notebooks must parse as valid nbformat 4.x JSON."""
    for name in ("01_fraud_eda.ipynb", "04_credit_risk_eda.ipynb"):
        path = Path(PROJECT_ROOT) / "notebooks" / name
        assert path.exists(), f"Missing notebook: {path}"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["nbformat"] == 4
        assert len(data["cells"]) >= 8
