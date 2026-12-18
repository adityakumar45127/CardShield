"""Unit tests for Phase 7 SHAP explainability, PSI stability, and error analysis."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import PROJECT_ROOT
from src.explainability import (
    classify_psi,
    compute_psi,
    compute_shap_explanation,
    consolidate_model_comparisons,
    error_analysis_summary,
    explain_single_prediction,
    feature_stability_report,
)
from src.preprocessing import build_preprocessor


def test_psi_detects_identical_vs_shifted() -> None:
    """Identical distributions have PSI ~ 0; strongly shifted have PSI >= 0.25."""
    rng = np.random.default_rng(42)
    base = rng.normal(0.0, 1.0, size=1000)
    shifted = rng.normal(2.5, 1.0, size=1000)

    psi_same = compute_psi(base, base)
    psi_shift = compute_psi(base, shifted)
    assert psi_same < 0.01
    assert classify_psi(psi_same) == "Stable"
    assert psi_shift >= 0.25
    assert classify_psi(psi_shift) == "Significant Shift"

    df_a = pd.DataFrame({"x": base})
    df_b = pd.DataFrame({"x": shifted})
    rep = feature_stability_report(df_a, df_b, ["x"])
    assert rep.loc[0, "stability_status"] == "Significant Shift"


def test_error_analysis_counts_and_amounts() -> None:
    """TP/FP/FN/TN counts and dollar aggregates must match confusion matrix."""
    df = pd.DataFrame({"amt": [10.0, 20.0, 30.0, 40.0]})
    y_true = np.array([1, 0, 1, 0])
    y_prob = np.array([0.8, 0.7, 0.2, 0.1])
    res = error_analysis_summary(df, y_true, y_prob, threshold=0.5, amount_col="amt")
    assert res["counts"] == {"TP": 1, "FP": 1, "FN": 1, "TN": 1}
    assert res["amount_by_outcome"]["TP"]["total"] == 10.0
    assert res["amount_by_outcome"]["FN"]["total"] == 30.0


def test_shap_works_for_tree_and_linear_pipelines() -> None:
    """SHAP explanations work cleanly on both tree and logistic-regression pipelines."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "num1": rng.normal(0, 1, 120),
            "num2": rng.normal(5, 2, 120),
            "cat": rng.choice(["A", "B"], 120),
        }
    )
    y = ((df["num1"] + 0.5 * (df["cat"] == "A").astype(int)) > 0.2).astype(int).to_numpy()

    for model, scale in [
        (DecisionTreeClassifier(max_depth=4, random_state=42), False),
        (LogisticRegression(random_state=42), True),
    ]:
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(["num1", "num2"], ["cat"], scale_numeric=scale)),
                ("model", model),
            ]
        )
        pipe.fit(df, y)
        global_exp = compute_shap_explanation(pipe, df.iloc[:20], background_data=df)
        assert global_exp["shap_values"].shape[0] == 20
        assert not global_exp["global_importance"].empty

        single_exp = explain_single_prediction(
            pipe, df.iloc[[0]], background_data=df, top_k=3, predicted_probability=0.73, target_label="fraud"
        )
        assert len(single_exp["contributions"]) == 3
        assert "73.0%" in single_exp["explanation_text"]
        assert "not causation" in single_exp["explanation_text"].lower()


def test_consolidate_model_comparisons(tmp_path: Path) -> None:
    """Combined table preserves explicit task separation."""
    f_csv = tmp_path / "f.csv"
    c_csv = tmp_path / "c.csv"
    out_csv = tmp_path / "all.csv"
    pd.DataFrame([{"model": "xgboost", "pr_auc": 0.5}]).to_csv(f_csv, index=False)
    pd.DataFrame([{"model": "logistic_regression", "pr_auc": 0.4}]).to_csv(c_csv, index=False)

    comb = consolidate_model_comparisons(f_csv, c_csv, out_csv)
    assert comb is not None and out_csv.exists()
    assert set(comb["task"]) == {"fraud_detection_ieee_cis", "credit_default_uci_350"}


def test_phase7_notebook_valid_json() -> None:
    """Notebook 06 must be valid nbformat 4 JSON."""
    nb_path = Path(PROJECT_ROOT) / "notebooks" / "06_model_explainability.ipynb"
    assert nb_path.exists()
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 6
