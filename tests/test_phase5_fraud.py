"""Unit tests for Phase 5 evaluation utilities and fraud modeling pipeline.

Uses small synthetic datasets inside `tmp_path` strictly to verify code paths,
artifact saving, and inference separation — NOT real benchmark metrics.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT
from src.evaluation import (
    calibration_summary,
    compute_binary_metrics,
    select_optimal_threshold,
    subgroup_fairness_metrics,
)
from src.feature_engineering import FraudTrainFittedAggregator, engineer_fraud_features
from src.fraud_model import predict_fraud_transaction, train_and_evaluate_fraud
from src.preprocessing import chronological_split


def test_compute_binary_metrics_exact_counts() -> None:
    """Verify confusion counts, FPR, FNR, precision, recall, and F1 math."""
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.6, 0.3, 0.8, 0.4])
    m = compute_binary_metrics(y_true, y_prob, threshold=0.5)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (3, 1, 1, 1)
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["fpr"] == 0.25
    assert m["fnr"] == 0.5
    assert m["pr_auc"] is not None and m["roc_auc"] is not None


def test_select_optimal_threshold_strategies() -> None:
    """Threshold selector finds valid cutoffs for F1 and max_recall_at_fpr."""
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.05, 0.1, 0.15, 0.25, 0.4, 0.55, 0.75, 0.9])
    thr_f1 = select_optimal_threshold(y_true, y_prob, strategy="f1")
    thr_fpr = select_optimal_threshold(y_true, y_prob, strategy="max_recall_at_fpr", max_fpr=0.2)
    assert 0.02 <= thr_f1 <= 0.98
    assert 0.02 <= thr_fpr <= 0.98


def test_calibration_and_subgroup_fairness() -> None:
    """Verify ECE bounds and exploratory subgroup metric table columns."""
    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.4, 0.6])
    groups = pd.Series(["A", "A", "A", "A", "B", "B", "B", "B"])

    cal = calibration_summary(y_true, y_prob, n_bins=5)
    assert 0.0 <= cal["ece"] <= 1.0
    assert 0.0 <= cal["brier_score"] <= 1.0

    fair = subgroup_fairness_metrics(y_true, y_prob, groups, threshold=0.5)
    assert set(fair["group"]) == {"A", "B"}
    assert "recall_tpr" in fair.columns and "fpr" in fair.columns


def test_fraud_training_and_inference_end_to_end(tmp_path: Path) -> None:
    """All 5 fraud models train, serialize, evaluate, and score a single unseen row."""
    rng = np.random.default_rng(42)
    n = 360
    is_fraud = (rng.random(n) < 0.18).astype(int)
    raw = pd.DataFrame(
        {
            "TransactionID": np.arange(1, n + 1),
            "TransactionDT": np.arange(1, n + 1) * 300,
            "TransactionAmt": np.where(is_fraud == 1, rng.uniform(150, 500, n), rng.uniform(10, 120, n)),
            "ProductCD": np.where(is_fraud == 1, "C", rng.choice(["W", "H"], n)),
            "card1": rng.integers(1000, 1020, n),
            "card4": rng.choice(["visa", "mastercard"], n),
            "card6": rng.choice(["credit", "debit"], n),
            "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", None], n),
            "R_emaildomain": rng.choice(["gmail.com", None], n),
            "DeviceType": rng.choice(["desktop", "mobile", None], n),
            "id_01": np.where(is_fraud == 1, -15.0, -2.0),
            "isFraud": is_fraud,
        }
    )

    tr_raw, va_raw, te_raw = chronological_split(raw, time_col="TransactionDT")
    tr_fe = engineer_fraud_features(tr_raw)
    va_fe = engineer_fraud_features(va_raw)
    te_fe = engineer_fraud_features(te_raw)

    agg = FraudTrainFittedAggregator().fit(tr_fe)
    tr_fe = agg.transform(tr_fe)
    va_fe = agg.transform(va_fe)
    te_fe = agg.transform(te_fe)

    models_dir = tmp_path / "models_fraud"
    report_csv = tmp_path / "fraud_comp.csv"
    meta = train_and_evaluate_fraud(
        tr_fe,
        va_fe,
        te_fe,
        agg,
        output_models_dir=models_dir,
        output_report_csv=report_csv,
    )
    assert report_csv.exists()
    comp = pd.read_csv(report_csv)
    assert set(comp["model"]) == {
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "xgboost",
        "isolation_forest",
    }
    assert meta["best_model_by_val_pr_auc"] in {
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "xgboost",
    }

    # Test separate inference path on 1 unseen transaction
    sample_row = raw.iloc[[0]].drop(columns=["isFraud", "TransactionID"])
    pred = predict_fraud_transaction(sample_row, models_dir=models_dir)
    assert len(pred) == 1
    assert 0.0 <= float(pred.loc[0, "fraud_probability"]) <= 1.0
    assert pred.loc[0, "risk_tier"] in {"Low", "Medium", "High"}

    # Also confirm Isolation Forest inference path works
    iso_pred = predict_fraud_transaction(sample_row, model_name="isolation_forest", models_dir=models_dir)
    assert 0.0 <= float(iso_pred.loc[0, "fraud_probability"]) <= 1.0


def test_phase5_notebook_valid_json() -> None:
    """Notebook 03 must be valid nbformat 4 JSON."""
    nb_path = Path(PROJECT_ROOT) / "notebooks" / "03_fraud_modeling.ipynb"
    assert nb_path.exists()
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 6
