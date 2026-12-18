"""Unit tests for Phase 6 credit default risk modeling pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT
from src.credit_risk_model import predict_credit_default, train_and_evaluate_credit


def _make_synthetic_credit_df(n: int = 320) -> pd.DataFrame:
    """Create a tiny synthetic UCI-schema table strictly for pipeline unit testing."""
    rng = np.random.default_rng(42)
    pay_0 = rng.choice([-2, -1, 0, 1, 2, 3], size=n, p=[0.1, 0.2, 0.4, 0.1, 0.15, 0.05])
    prob_default = np.clip(0.08 + 0.22 * np.maximum(pay_0, 0), 0.05, 0.90)
    target = (rng.random(n) < prob_default).astype(int)
    data: dict[str, object] = {
        "ID": np.arange(1, n + 1),
        "LIMIT_BAL": rng.choice([20000, 50000, 100000, 200000, 300000], size=n),
        "SEX": rng.choice([1, 2], size=n),
        "EDUCATION": rng.choice([1, 2, 3, 4, 0], size=n, p=[0.3, 0.45, 0.18, 0.05, 0.02]),
        "MARRIAGE": rng.choice([1, 2, 3, 0], size=n, p=[0.45, 0.5, 0.03, 0.02]),
        "AGE": rng.integers(21, 65, size=n),
        "PAY_0": pay_0,
    }
    for i in range(2, 7):
        data[f"PAY_{i}"] = rng.choice([-1, 0, 1, 2], size=n)
    for i in range(1, 7):
        data[f"BILL_AMT{i}"] = rng.uniform(0, 80000, size=n).round(2)
        data[f"PAY_AMT{i}"] = rng.uniform(0, 20000, size=n).round(2)
    data["default payment next month"] = target
    return pd.DataFrame(data)


def test_credit_training_calibration_fairness_and_inference(tmp_path: Path) -> None:
    """All 4 credit models train, calibrate, run fairness audit, save, and infer cleanly."""
    df = _make_synthetic_credit_df(320)
    models_dir = tmp_path / "models_credit"
    report_csv = tmp_path / "credit_comp.csv"
    fair_csv = tmp_path / "credit_fairness.csv"

    meta = train_and_evaluate_credit(
        df,
        output_models_dir=models_dir,
        output_report_csv=report_csv,
        output_fairness_csv=fair_csv,
    )
    assert report_csv.exists()
    assert fair_csv.exists()
    comp = pd.read_csv(report_csv)
    assert set(comp["model"]) == {
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "xgboost",
    }
    assert "SEX" in meta["excluded_sensitive_features"]
    assert "responsible_ai_disclaimer" in meta
    assert (models_dir / f"credit_{meta['best_model_by_val_pr_auc']}_calibrated.joblib").exists()

    fair = pd.read_csv(fair_csv)
    assert set(fair["attribute"]) == {"SEX", "EDUCATION", "MARRIAGE"}

    # Separate inference check (uses calibrated best model by default)
    sample = df.iloc[[0]].drop(columns=["ID", "default payment next month"])
    pred = predict_credit_default(sample, models_dir=models_dir, use_calibrated=True)
    assert len(pred) == 1
    assert 0.0 <= float(pred.loc[0, "default_probability"]) <= 1.0
    assert pred.loc[0, "risk_band"] in {"Lower Risk", "Moderate Risk", "Elevated Risk"}


def test_phase6_notebook_valid_json() -> None:
    """Notebook 05 must be valid nbformat 4 JSON."""
    nb_path = Path(PROJECT_ROOT) / "notebooks" / "05_credit_risk_modeling.ipynb"
    assert nb_path.exists()
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 6
