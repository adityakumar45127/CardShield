"""Phase 6: Credit Default Risk Machine Learning Pipeline (Dataset B: UCI 350).

Completely independent from Dataset A (IEEE-CIS Fraud Detection).
Trains and compares 4 models on stratified train / validation / test splits:
  1. Logistic Regression (most interpretable linear baseline, scaled features)
  2. Decision Tree (rule-based interpretable baseline)
  3. Random Forest (bagged ensemble)
  4. XGBoost (gradient boosted trees)

Includes probability calibration diagnostics (Brier score, ECE, reliability bins)
and an exploratory post-hoc fairness subgroup audit (SEX excluded from default
model features and retained only for diagnostic reporting).

Disclaimer: NOT approved for real lending/credit decisions without further
external validation, regulatory governance, and formal fairness review.

Usage:
    python -m src.credit_risk_model
    python -m src.credit_risk_model --fetch-uci
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    MODELS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    UCI_CREDIT_CSV,
    UCI_CREDIT_XLS,
    configure_logging,
)
from src.evaluation import (
    build_comparison_table,
    calibration_summary,
    compute_binary_metrics,
    select_optimal_threshold,
    subgroup_fairness_metrics,
)
from src.feature_engineering import (
    CREDIT_CATEGORICAL_FEATURES,
    CREDIT_NUMERIC_FEATURES,
    engineer_credit_features,
)
from src.preprocessing import build_preprocessor, stratified_split

logger = configure_logging("cardshield.credit_risk_model")

CREDIT_MODELS_DIR = MODELS_DIR / "credit"
CREDIT_ALL_MODEL_COLS = CREDIT_NUMERIC_FEATURES + CREDIT_CATEGORICAL_FEATURES


def load_credit_raw(fetch_uci: bool = False) -> pd.DataFrame:
    """Load UCI Default of Credit Card Clients from local CSV/XLS or ucimlrepo."""
    if UCI_CREDIT_CSV.exists():
        df = pd.read_csv(UCI_CREDIT_CSV)
    elif UCI_CREDIT_XLS.exists():
        df = pd.read_excel(UCI_CREDIT_XLS, header=1)
    elif fetch_uci:
        logger.info("Fetching UCI Dataset 350 via ucimlrepo...")
        from ucimlrepo import fetch_ucirepo

        ds = fetch_ucirepo(id=350)
        df = ds.data.original.copy()
        expected = [
            "ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
            "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
            "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
            "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
            "default payment next month",
        ]
        if len(df.columns) == len(expected):
            df.columns = expected
    else:
        raise FileNotFoundError(
            f"UCI dataset not found at {UCI_CREDIT_CSV} or {UCI_CREDIT_XLS}. "
            "Download it (see data/README.md) or pass --fetch-uci."
        )

    df.columns = [str(c).strip() for c in df.columns]
    if "PAY_1" in df.columns and "PAY_0" not in df.columns:
        df = df.rename(columns={"PAY_1": "PAY_0"})
    return df


def _resolve_target_col(df: pd.DataFrame) -> str:
    candidates = [c for c in df.columns if "default" in c.lower()]
    if not candidates:
        raise ValueError(f"Could not find target column in credit dataset: {list(df.columns)}")
    return candidates[0]


def _build_credit_models(scale_pos_weight: float, random_state: int) -> dict[str, tuple[bool, Any]]:
    return {
        "logistic_regression": (
            True,
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                C=0.5,
                random_state=random_state,
            ),
        ),
        "decision_tree": (
            False,
            DecisionTreeClassifier(
                max_depth=6,
                min_samples_leaf=40,
                class_weight="balanced",
                random_state=random_state,
            ),
        ),
        "random_forest": (
            False,
            RandomForestClassifier(
                n_estimators=250,
                max_depth=12,
                min_samples_leaf=15,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=random_state,
            ),
        ),
        "xgboost": (
            False,
            XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.04,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                tree_method="hist",
                eval_metric="aucpr",
                n_jobs=-1,
                random_state=random_state,
            ),
        ),
    }


def assign_credit_risk_tier(probability: float, high_threshold: float) -> str:
    """Map predicted default probability to an indicative risk band."""
    medium_threshold = max(0.10, high_threshold * 0.5)
    if probability >= high_threshold:
        return "Elevated Risk"
    if probability >= medium_threshold:
        return "Moderate Risk"
    return "Lower Risk"


def train_and_evaluate_credit(
    raw_df: pd.DataFrame,
    output_models_dir: Path = CREDIT_MODELS_DIR,
    output_report_csv: Path = REPORTS_DIR / "credit_model_comparison.csv",
    output_fairness_csv: Path = REPORTS_DIR / "credit_fairness_audit.csv",
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Train 4 credit-risk models, evaluate calibration & fairness, and save artifacts."""
    target_col = _resolve_target_col(raw_df)
    train_raw, val_raw, test_raw = stratified_split(
        raw_df, target_col=target_col, train_frac=0.70, val_frac=0.15, random_state=random_state
    )

    train_fe = engineer_credit_features(train_raw)
    val_fe = engineer_credit_features(val_raw)
    test_fe = engineer_credit_features(test_raw)

    X_train = train_fe[CREDIT_ALL_MODEL_COLS]
    y_train = train_fe[target_col].astype(int).to_numpy()
    X_val = val_fe[CREDIT_ALL_MODEL_COLS]
    y_val = val_fe[target_col].astype(int).to_numpy()
    X_test = test_fe[CREDIT_ALL_MODEL_COLS]
    y_test = test_fe[target_col].astype(int).to_numpy()

    pos = int(y_train.sum())
    neg = int(len(y_train) - pos)
    if pos == 0 or neg == 0:
        raise ValueError("Credit training split must contain both classes.")
    scale_pos_weight = neg / pos

    output_models_dir.mkdir(parents=True, exist_ok=True)
    output_report_csv.parent.mkdir(parents=True, exist_ok=True)
    output_fairness_csv.parent.mkdir(parents=True, exist_ok=True)

    comparison_records: list[dict[str, Any]] = []
    model_details: dict[str, Any] = {}
    val_probs_by_model: dict[str, np.ndarray] = {}
    test_probs_by_model: dict[str, np.ndarray] = {}

    for name, (needs_scaling, estimator) in _build_credit_models(scale_pos_weight, random_state).items():
        logger.info("Training credit default model: %s", name)
        prep = build_preprocessor(
            numeric_cols=CREDIT_NUMERIC_FEATURES,
            categorical_cols=CREDIT_CATEGORICAL_FEATURES,
            scale_numeric=needs_scaling,
            sparse_output=False,
        )
        pipe = Pipeline(steps=[("preprocessor", prep), ("model", estimator)])
        pipe.fit(X_train, y_train)

        val_probs = pipe.predict_proba(X_val)[:, 1]
        test_probs = pipe.predict_proba(X_test)[:, 1]
        val_probs_by_model[name] = val_probs
        test_probs_by_model[name] = test_probs

        opt_thr = select_optimal_threshold(y_val, val_probs, strategy="f1")
        val_metrics = compute_binary_metrics(y_val, val_probs, threshold=opt_thr)
        test_metrics = compute_binary_metrics(y_test, test_probs, threshold=opt_thr)
        cal_test = calibration_summary(y_test, test_probs, n_bins=10)

        joblib.dump(pipe, output_models_dir / f"credit_{name}.joblib")

        comparison_records.append(
            {
                "model": name,
                "val_pr_auc": val_metrics["pr_auc"],
                "val_roc_auc": val_metrics["roc_auc"],
                "tuned_threshold_f1": opt_thr,
                "ece": cal_test["ece"],
                **test_metrics,
            }
        )
        model_details[name] = {
            "tuned_threshold_f1": opt_thr,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "test_calibration": cal_test,
        }

    comparison_df = build_comparison_table(comparison_records)
    comparison_df.to_csv(output_report_csv, index=False)

    best_model_name = str(
        comparison_df.sort_values("val_pr_auc", ascending=False).iloc[0]["model"]
    )
    best_thr = float(model_details[best_model_name]["tuned_threshold_f1"])

    # Post-hoc sigmoid probability calibration fit ONLY via CV on train (no test peeking!)
    best_pipe_uncal = joblib.load(output_models_dir / f"credit_{best_model_name}.joblib")
    calibrated_model = CalibratedClassifierCV(best_pipe_uncal, method="sigmoid", cv=3)
    calibrated_model.fit(X_train, y_train)
    cal_probs_test = calibrated_model.predict_proba(X_test)[:, 1]
    cal_after = calibration_summary(y_test, cal_probs_test, n_bins=10)
    joblib.dump(calibrated_model, output_models_dir / f"credit_{best_model_name}_calibrated.joblib")

    # Exploratory subgroup fairness audit on untouched test split (best model)
    fairness_frames: list[pd.DataFrame] = []
    for demo_col in ["SEX", "EDUCATION", "MARRIAGE"]:
        if demo_col in test_raw.columns:
            sub = subgroup_fairness_metrics(
                y_test, test_probs_by_model[best_model_name], test_raw[demo_col], threshold=best_thr
            )
            sub.insert(0, "attribute", demo_col)
            fairness_frames.append(sub)
    if fairness_frames:
        fairness_df = pd.concat(fairness_frames, ignore_index=True)
        fairness_df.to_csv(output_fairness_csv, index=False)

    metadata: dict[str, Any] = {
        "pipeline": "credit_default_risk",
        "dataset": "UCI Default of Credit Card Clients (Dataset 350, Stratified Split)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": random_state,
        "split_sizes": {"train": len(train_df := train_raw), "val": len(val_raw), "test": len(test_raw)},
        "train_default_rate": round(pos / len(y_train), 6),
        "test_prevalence_pr_auc_baseline": round(float(y_test.mean()), 6),
        "numeric_features": CREDIT_NUMERIC_FEATURES,
        "categorical_features": CREDIT_CATEGORICAL_FEATURES,
        "excluded_sensitive_features": ["SEX"],
        "best_model_by_val_pr_auc": best_model_name,
        "recommended_threshold": best_thr,
        "best_model_calibrated_test_summary": {
            "brier_score": cal_after["brier_score"],
            "ece": cal_after["ece"],
        },
        "models": model_details,
        "responsible_ai_disclaimer": (
            "Educational public-benchmark experiment (Taiwan, 2005). NOT suitable for "
            "real lending or underwriting decisions without external validation, drift "
            "monitoring, legal compliance review, and formal fairness governance."
        ),
    }
    meta_path = output_models_dir / "credit_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved credit comparison to %s and metadata to %s", output_report_csv, meta_path)
    return metadata


def predict_credit_default(
    raw_df: pd.DataFrame,
    model_name: str | None = None,
    use_calibrated: bool = True,
    models_dir: Path = CREDIT_MODELS_DIR,
) -> pd.DataFrame:
    """Inference-only helper scoring raw UCI-schema customer records."""
    meta_path = models_dir / "credit_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Credit metadata not found at {meta_path}. Train models first.")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    chosen = model_name or metadata["best_model_by_val_pr_auc"]
    threshold = float(metadata["models"][chosen]["tuned_threshold_f1"])

    fe = engineer_credit_features(raw_df)
    X = fe[CREDIT_ALL_MODEL_COLS]

    cal_path = models_dir / f"credit_{chosen}_calibrated.joblib"
    if use_calibrated and cal_path.exists():
        model = joblib.load(cal_path)
    else:
        model = joblib.load(models_dir / f"credit_{chosen}.joblib")
    probs = model.predict_proba(X)[:, 1]

    return pd.DataFrame(
        {
            "model": f"{chosen}{'_calibrated' if (use_calibrated and cal_path.exists()) else ''}",
            "default_probability": np.round(probs, 5),
            "threshold": threshold,
            "predicted_default": (probs >= threshold).astype(int),
            "risk_band": [assign_credit_risk_tier(float(p), threshold) for p in probs],
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate CardShield credit default models.")
    parser.add_argument("--fetch-uci", action="store_true", help="Fetch UCI 350 if local file is missing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_df = load_credit_raw(fetch_uci=args.fetch_uci)
    meta = train_and_evaluate_credit(raw_df)
    print(f"Best model (by val PR-AUC): {meta['best_model_by_val_pr_auc']}")
    print(f"Comparison report saved to: {REPORTS_DIR / 'credit_model_comparison.csv'}")


if __name__ == "__main__":
    main()
