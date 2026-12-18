"""Shared evaluation metrics, threshold tuning, calibration, and fairness helpers.

Used identically by both Fraud Detection (Phase 5) and Credit Default Risk
(Phase 6) pipelines so model comparisons remain consistent and auditable.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_binary_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute comprehensive binary classification metrics at a given threshold.

    Note: `accuracy` is included for transparency only and must NOT be used as
    the primary selection criterion for imbalanced fraud/default tasks.
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    y_pred = (yp >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(yt, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    has_both_classes = len(np.unique(yt)) == 2
    roc_auc = float(roc_auc_score(yt, yp)) if has_both_classes else float("nan")
    pr_auc = float(average_precision_score(yt, yp)) if has_both_classes else float("nan")
    brier = float(brier_score_loss(yt, np.clip(yp, 0.0, 1.0)))

    return {
        "threshold": round(float(threshold), 4),
        "n_samples": int(len(yt)),
        "positive_rate_actual": round(float(yt.mean()), 6) if len(yt) else 0.0,
        "positive_rate_predicted": round(float(y_pred.mean()), 6) if len(y_pred) else 0.0,
        "precision": round(float(precision_score(yt, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(yt, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4) if not np.isnan(roc_auc) else None,
        "pr_auc": round(pr_auc, 4) if not np.isnan(pr_auc) else None,
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "brier_score": round(brier, 4),
        "accuracy_ref_only": round(float(accuracy_score(yt, y_pred)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def threshold_sweep(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Evaluate precision, recall, F1, FPR, and FNR across candidate thresholds."""
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)
    rows = [compute_binary_metrics(y_true, y_prob, threshold=float(t)) for t in thresholds]
    return pd.DataFrame(rows)


def select_optimal_threshold(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    strategy: str = "f1",
    max_fpr: float = 0.05,
    thresholds: np.ndarray | None = None,
) -> float:
    """Select decision threshold strictly on validation predictions.

    Supported strategies:
      - 'f1': maximizes F1-score.
      - 'max_recall_at_fpr': maximizes recall subject to FPR <= max_fpr.
    """
    if thresholds is None:
        thresholds = np.linspace(0.02, 0.98, 97)
    sweep = threshold_sweep(y_true, y_prob, thresholds=thresholds)

    if strategy == "f1":
        best_idx = int(sweep["f1"].idxmax())
        return float(sweep.loc[best_idx, "threshold"])
    if strategy == "max_recall_at_fpr":
        feasible = sweep[sweep["fpr"] <= max_fpr]
        if feasible.empty:
            best_idx = int(sweep["fpr"].idxmin())
            return float(sweep.loc[best_idx, "threshold"])
        best_idx = int(feasible.sort_values(["recall", "precision"], ascending=False).index[0])
        return float(sweep.loc[best_idx, "threshold"])
    raise ValueError(f"Unsupported threshold strategy: {strategy}")


def calibration_summary(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute binned calibration curve coordinates and Expected Calibration Error (ECE)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(yp, bins[1:-1], right=False)

    bin_rows: list[dict[str, Any]] = []
    ece = 0.0
    n_total = max(1, len(yt))
    for b in range(n_bins):
        mask = bin_ids == b
        count = int(mask.sum())
        if count == 0:
            continue
        mean_pred = float(yp[mask].mean())
        frac_pos = float(yt[mask].mean())
        ece += (count / n_total) * abs(frac_pos - mean_pred)
        bin_rows.append(
            {
                "bin": b,
                "bin_low": round(float(bins[b]), 2),
                "bin_high": round(float(bins[b + 1]), 2),
                "count": count,
                "mean_predicted_prob": round(mean_pred, 4),
                "observed_positive_rate": round(frac_pos, 4),
            }
        )

    return {
        "brier_score": round(float(brier_score_loss(yt, yp)), 4),
        "ece": round(float(ece), 4),
        "bins": bin_rows,
    }


def subgroup_fairness_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    groups: pd.Series,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Compute exploratory error-rate diagnostics across demographic/segment groups.

    Disclaimer: This is an exploratory diagnostic — NOT proof of fairness or
    regulatory compliance.
    """
    frame = pd.DataFrame(
        {
            "y_true": np.asarray(y_true, dtype=int),
            "y_prob": np.asarray(y_prob, dtype=float),
            "group": groups.fillna("MISSING").astype(str).to_numpy(),
        }
    )
    rows: list[dict[str, Any]] = []
    for grp_name, part in frame.groupby("group"):
        metrics = compute_binary_metrics(part["y_true"], part["y_prob"], threshold=threshold)
        rows.append(
            {
                "group": grp_name,
                "n_samples": metrics["n_samples"],
                "actual_positive_rate": metrics["positive_rate_actual"],
                "selection_rate": metrics["positive_rate_predicted"],
                "precision": metrics["precision"],
                "recall_tpr": metrics["recall"],
                "fpr": metrics["fpr"],
                "fnr": metrics["fnr"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
            }
        )
    return pd.DataFrame(rows).sort_values("n_samples", ascending=False).reset_index(drop=True)


def build_comparison_table(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a model comparison table sorted by PR-AUC descending."""
    df = pd.DataFrame(records)
    if "pr_auc" in df.columns:
        df = df.sort_values("pr_auc", ascending=False, na_position="last")
    return df.reset_index(drop=True)
