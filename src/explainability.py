"""Phase 7: SHAP explainability, feature stability (PSI), and error analysis.

Works cleanly with CardShield's serialized scikit-learn Pipelines for BOTH
independent tracks (Fraud Detection and Credit Default Risk):
  - Uses `shap.TreeExplainer` for Decision Tree, Random Forest, and XGBoost.
  - Uses `shap.LinearExplainer` for Logistic Regression.
  - Never describes SHAP attributions as proof of causation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import REPORTS_DIR, configure_logging

logger = configure_logging("cardshield.explainability")


def compute_psi(
    expected: pd.Series | np.ndarray,
    actual: pd.Series | np.ndarray,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between reference and target arrays.

    Rule-of-thumb benchmarks:
      - PSI < 0.10: stable distribution
      - 0.10 <= PSI < 0.25: moderate shift (monitor closely)
      - PSI >= 0.25: significant shift (investigate drift / retraining)
    """
    exp = pd.to_numeric(pd.Series(expected), errors="coerce").dropna().to_numpy(dtype=float)
    act = pd.to_numeric(pd.Series(actual), errors="coerce").dropna().to_numpy(dtype=float)
    if exp.size < 2 or act.size < 2:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if edges.size < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    exp_pct = np.clip(exp_counts / max(1, exp.size), eps, 1.0)
    act_pct = np.clip(act_counts / max(1, act.size), eps, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def classify_psi(psi_value: float) -> str:
    """Map numeric PSI to monitoring status band."""
    if psi_value < 0.10:
        return "Stable"
    if psi_value < 0.25:
        return "Moderate Shift"
    return "Significant Shift"


def feature_stability_report(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    numeric_cols: list[str],
    bins: int = 10,
) -> pd.DataFrame:
    """Compute PSI drift diagnostics across numeric features (train vs. test)."""
    rows: list[dict[str, Any]] = []
    for col in numeric_cols:
        if col not in train_df.columns or col not in test_df.columns:
            continue
        psi = compute_psi(train_df[col], test_df[col], bins=bins)
        rows.append(
            {
                "feature": col,
                "psi": round(psi, 4),
                "stability_status": classify_psi(psi),
                "train_missing_pct": round(float(train_df[col].isna().mean() * 100), 2),
                "test_missing_pct": round(float(test_df[col].isna().mean() * 100), 2),
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def error_analysis_summary(
    df: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    threshold: float,
    amount_col: str | None = None,
) -> dict[str, Any]:
    """Segment predictions into TP, FP, FN, TN for targeted error investigation."""
    frame = df.copy().reset_index(drop=True)
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    pred = (yp >= threshold).astype(int)

    outcome = np.where(
        (yt == 1) & (pred == 1),
        "TP",
        np.where(
            (yt == 0) & (pred == 1),
            "FP",
            np.where((yt == 1) & (pred == 0), "FN", "TN"),
        ),
    )
    frame["_outcome"] = outcome
    frame["_y_prob"] = yp

    counts = {k: int((outcome == k).sum()) for k in ("TP", "FP", "FN", "TN")}
    summary: dict[str, Any] = {"threshold": float(threshold), "counts": counts}

    if amount_col and amount_col in frame.columns:
        amt_summary: dict[str, dict[str, float]] = {}
        for bucket in ("TP", "FP", "FN", "TN"):
            sub = pd.to_numeric(frame.loc[frame["_outcome"] == bucket, amount_col], errors="coerce").dropna()
            if not sub.empty:
                amt_summary[bucket] = {
                    "count": int(len(sub)),
                    "total": round(float(sub.sum()), 2),
                    "mean": round(float(sub.mean()), 2),
                    "median": round(float(sub.median()), 2),
                }
        summary["amount_by_outcome"] = amt_summary

    return summary


def _extract_positive_class_shap(raw_values: Any, expected_value: Any) -> tuple[np.ndarray, float]:
    """Normalize SHAP values & base value for binary positive class across shap versions."""
    if isinstance(raw_values, list):
        vals = np.asarray(raw_values[1] if len(raw_values) > 1 else raw_values[0], dtype=float)
    else:
        arr = np.asarray(raw_values, dtype=float)
        if arr.ndim == 3:
            vals = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
        else:
            vals = arr

    if isinstance(expected_value, (list, tuple, np.ndarray)):
        ev_arr = np.asarray(expected_value, dtype=float).ravel()
        base = float(ev_arr[1] if ev_arr.size > 1 else ev_arr[0])
    else:
        base = float(expected_value)
    return vals, base


def _clean_feature_name(raw_name: str) -> str:
    return raw_name.replace("num__", "").replace("cat__", "")


def compute_shap_explanation(
    pipeline: Pipeline,
    X_sample: pd.DataFrame,
    background_data: pd.DataFrame | None = None,
    max_samples: int = 300,
) -> dict[str, Any]:
    """Compute global and local SHAP explanations for a fitted sklearn Pipeline."""
    import shap

    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]

    sample_df = X_sample.iloc[:max_samples] if len(X_sample) > max_samples else X_sample
    X_trans = preprocessor.transform(sample_df)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()
    X_trans = np.asarray(X_trans, dtype=float)

    raw_names = list(preprocessor.get_feature_names_out())
    feature_names = [_clean_feature_name(n) for n in raw_names]

    if isinstance(estimator, LogisticRegression):
        bg_df = background_data if background_data is not None else sample_df
        X_bg = preprocessor.transform(bg_df.iloc[: min(200, len(bg_df))])
        if hasattr(X_bg, "toarray"):
            X_bg = X_bg.toarray()
        explainer = shap.LinearExplainer(estimator, np.asarray(X_bg, dtype=float))
        raw_shap = explainer.shap_values(X_trans)
        base_raw = explainer.expected_value
    else:
        explainer = shap.TreeExplainer(estimator)
        raw_shap = explainer.shap_values(X_trans)
        base_raw = explainer.expected_value

    shap_vals, base_val = _extract_positive_class_shap(raw_shap, base_raw)
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    global_df = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "shap_values": shap_vals,
        "base_value": base_val,
        "X_transformed": X_trans,
        "feature_names": feature_names,
        "global_importance": global_df,
    }


def explain_single_prediction(
    pipeline: Pipeline,
    single_row_df: pd.DataFrame,
    background_data: pd.DataFrame | None = None,
    top_k: int = 8,
    predicted_probability: float | None = None,
    target_label: str = "fraud",
) -> dict[str, Any]:
    """Generate a structured SHAP attribution and plain-language summary for one record."""
    if len(single_row_df) != 1:
        raise ValueError("single_row_df must contain exactly 1 row.")

    exp = compute_shap_explanation(
        pipeline,
        single_row_df,
        background_data=background_data,
        max_samples=1,
    )
    row_shap = exp["shap_values"][0]
    row_vals = exp["X_transformed"][0]
    names = exp["feature_names"]

    contrib_df = pd.DataFrame(
        {
            "feature": names,
            "transformed_value": np.round(row_vals, 4),
            "shap_value": np.round(row_shap, 4),
            "abs_shap": np.abs(row_shap),
            "direction": np.where(row_shap >= 0, "Increases Risk Score", "Decreases Risk Score"),
        }
    ).sort_values("abs_shap", ascending=False)

    top_df = contrib_df.head(top_k).drop(columns=["abs_shap"]).reset_index(drop=True)

    up_feats = top_df[top_df["shap_value"] > 0]["feature"].head(3).tolist()
    down_feats = top_df[top_df["shap_value"] < 0]["feature"].head(2).tolist()
    prob_txt = (
        f"{predicted_probability * 100:.1f}%"
        if predicted_probability is not None
        else "the predicted score"
    )
    parts = [f"The model estimated a {target_label} risk probability of {prob_txt}."]
    if up_feats:
        parts.append(f"Top features pushing the score higher: {', '.join(up_feats)}.")
    if down_feats:
        parts.append(f"Top features pushing the score lower: {', '.join(down_feats)}.")
    parts.append("Note: Feature contributions reflect statistical model associations, not causation.")

    return {
        "base_value": round(float(exp["base_value"]), 4),
        "contributions": top_df,
        "explanation_text": " ".join(parts),
    }


def consolidate_model_comparisons(
    fraud_csv: Path = REPORTS_DIR / "fraud_model_comparison.csv",
    credit_csv: Path = REPORTS_DIR / "credit_model_comparison.csv",
    output_csv: Path = REPORTS_DIR / "model_comparison.csv",
) -> pd.DataFrame | None:
    """Combine fraud and credit comparison CSVs into one labeled summary table."""
    frames: list[pd.DataFrame] = []
    if fraud_csv.exists():
        f_df = pd.read_csv(fraud_csv)
        f_df.insert(0, "task", "fraud_detection_ieee_cis")
        frames.append(f_df)
    if credit_csv.exists():
        c_df = pd.read_csv(credit_csv)
        c_df.insert(0, "task", "credit_default_uci_350")
        frames.append(c_df)
    if not frames:
        return None
    combined = pd.concat(frames, ignore_index=True, sort=False)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_csv, index=False)
    logger.info("Saved consolidated model comparison to %s", output_csv)
    return combined
