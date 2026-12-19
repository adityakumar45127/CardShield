"""Phase 5: Fraud Detection Machine Learning Pipeline (Dataset A: IEEE-CIS).

Trains and evaluates 5 models using a strict chronological split:
  1. Logistic Regression (interpretable linear baseline, class_weight='balanced')
  2. Decision Tree (rule-based interpretable baseline, class_weight='balanced')
  3. Random Forest (bagged ensemble, class_weight='balanced_subsample')
  4. XGBoost (gradient boosting, scale_pos_weight=neg/pos, hist tree method)
  5. Isolation Forest (unsupervised anomaly detection experiment; fit on X_train only)

Optional SMOTE oversampling is applied strictly inside the training pipeline
(never before splitting) when `--use-smote` is passed and `imbalanced-learn` is installed.

Usage:
    python -m src.fraud_model --max-train-rows 200000
    python -m src.fraud_model --use-smote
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
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    IEEE_TRAIN_IDENTITY,
    IEEE_TRAIN_TRANSACTION,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    configure_logging,
)
from src.evaluation import (
    build_comparison_table,
    compute_binary_metrics,
    select_optimal_threshold,
)
from src.feature_engineering import (
    FRAUD_AGG_FEATURES,
    FRAUD_CATEGORICAL_FEATURES,
    FRAUD_NUMERIC_FEATURES,
    FRAUD_RAW_INPUT_COLS,
    FraudTrainFittedAggregator,
    engineer_fraud_features,
)
from src.preprocessing import (
    assert_no_temporal_leakage,
    build_preprocessor,
    chronological_split,
    downcast_numeric,
)

logger = configure_logging("cardshield.fraud_model")

FRAUD_MODELS_DIR = MODELS_DIR / "fraud"
FRAUD_NUM_MODEL_COLS = FRAUD_NUMERIC_FEATURES + FRAUD_AGG_FEATURES
FRAUD_CAT_MODEL_COLS = FRAUD_CATEGORICAL_FEATURES
FRAUD_ALL_MODEL_COLS = FRAUD_NUM_MODEL_COLS + FRAUD_CAT_MODEL_COLS


class IsolationForestScorer:
    """Wrapper turning Isolation Forest decision_function into [0, 1] anomaly score.

    Bounds are fitted strictly on X_train so validation/test scores never leak.
    """

    def __init__(self, estimator: IsolationForest, min_score: float, max_score: float) -> None:
        self.estimator = estimator
        self.min_score = min_score
        self.max_score = max_score

    def score_samples_normalized(self, X: np.ndarray) -> np.ndarray:
        raw_anomaly = -self.estimator.decision_function(X)
        denom = self.max_score - self.min_score
        if denom <= 0:
            return np.zeros_like(raw_anomaly, dtype=float)
        return np.clip((raw_anomaly - self.min_score) / denom, 0.0, 1.0)


def load_or_prepare_fraud_splits(
    max_train_rows: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, FraudTrainFittedAggregator]:
    """Load preprocessed Parquet splits if available, else build chronologically from raw CSVs."""
    train_pq = PROCESSED_DATA_DIR / "fraud_train.parquet"
    val_pq = PROCESSED_DATA_DIR / "fraud_val.parquet"
    test_pq = PROCESSED_DATA_DIR / "fraud_test.parquet"

    if train_pq.exists() and val_pq.exists() and test_pq.exists():
        logger.info("Loading preprocessed Parquet splits from %s", PROCESSED_DATA_DIR)
        train_df = pd.read_parquet(train_pq)
        val_df = pd.read_parquet(val_pq)
        test_df = pd.read_parquet(test_pq)
        agg = FraudTrainFittedAggregator().fit(train_df)
    else:
        if not IEEE_TRAIN_TRANSACTION.exists():
            raise FileNotFoundError(
                f"Neither processed Parquet splits nor {IEEE_TRAIN_TRANSACTION} found. "
                "See data/README.md for setup instructions."
            )
        tx_cols = ["TransactionID", "isFraud"] + [
            c for c in FRAUD_RAW_INPUT_COLS if c not in {"DeviceType", "id_01"}
        ]
        tx = pd.read_csv(IEEE_TRAIN_TRANSACTION, usecols=tx_cols, low_memory=False)
        if IEEE_TRAIN_IDENTITY.exists():
            ident = pd.read_csv(
                IEEE_TRAIN_IDENTITY,
                usecols=["TransactionID", "DeviceType", "id_01"],
                low_memory=False,
            )
            raw_df = tx.merge(ident, on="TransactionID", how="left")
        else:
            raw_df = tx
        raw_df = downcast_numeric(raw_df)
        train_raw, val_raw, test_raw = chronological_split(raw_df, time_col="TransactionDT")
        train_fe = engineer_fraud_features(train_raw)
        val_fe = engineer_fraud_features(val_raw)
        test_fe = engineer_fraud_features(test_raw)
        agg = FraudTrainFittedAggregator()
        train_df = agg.fit_transform(train_fe)
        val_df = agg.transform(val_fe)
        test_df = agg.transform(test_fe)

    assert_no_temporal_leakage(train_df, val_df, test_df, time_col="TransactionDT")
    if max_train_rows and len(train_df) > max_train_rows:
        # Take the most recent `max_train_rows` inside train to preserve temporal continuity.
        train_df = train_df.tail(max_train_rows).reset_index(drop=True)
        logger.info("Subsampled most recent %d training rows for laptop memory.", len(train_df))
    return train_df, val_df, test_df, agg


def _build_supervised_models(scale_pos_weight: float, random_state: int) -> dict[str, tuple[bool, Any]]:
    """Return mapping: model_name -> (needs_scaling, estimator)."""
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
                max_depth=8,
                min_samples_leaf=50,
                class_weight="balanced",
                random_state=random_state,
            ),
        ),
        "random_forest": (
            False,
            RandomForestClassifier(
                n_estimators=200,
                max_depth=14,
                min_samples_leaf=20,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=random_state,
            ),
        ),
        "xgboost": (
            False,
            XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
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


def _wrap_pipeline(preprocessor, estimator, use_smote: bool, random_state: int):
    if use_smote:
        try:
            from imblearn.over_sampling import SMOTE
            from imblearn.pipeline import Pipeline as ImbPipeline
        except ImportError as exc:
            raise ImportError(
                "imbalanced-learn is required for --use-smote. Install with: pip install imbalanced-learn"
            ) from exc
        return ImbPipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("smote", SMOTE(sampling_strategy=0.2, random_state=random_state)),
                ("model", estimator),
            ]
        )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])


def assign_fraud_risk_tier(probability: float, high_threshold: float) -> str:
    """Map predicted fraud probability to an interpretable risk tier."""
    medium_threshold = max(0.05, high_threshold * 0.5)
    if probability >= high_threshold:
        return "High"
    if probability >= medium_threshold:
        return "Medium"
    return "Low"


def train_and_evaluate_fraud(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    aggregator: FraudTrainFittedAggregator,
    use_smote: bool = False,
    output_models_dir: Path = FRAUD_MODELS_DIR,
    output_report_csv: Path = REPORTS_DIR / "fraud_model_comparison.csv",
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Train all 5 fraud models, tune thresholds on val, and evaluate once on test."""
    assert_no_temporal_leakage(train_df, val_df, test_df, time_col="TransactionDT")

    X_train = train_df[FRAUD_ALL_MODEL_COLS]
    y_train = train_df["isFraud"].astype(int).to_numpy()
    X_val = val_df[FRAUD_ALL_MODEL_COLS]
    y_val = val_df["isFraud"].astype(int).to_numpy()
    X_test = test_df[FRAUD_ALL_MODEL_COLS]
    y_test = test_df["isFraud"].astype(int).to_numpy()

    pos = int(y_train.sum())
    neg = int(len(y_train) - pos)
    if pos == 0 or neg == 0:
        raise ValueError("Training split must contain both genuine and fraudulent samples.")
    scale_pos_weight = neg / pos
    train_fraud_rate = pos / len(y_train)

    output_models_dir.mkdir(parents=True, exist_ok=True)
    output_report_csv.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(aggregator, output_models_dir / "fraud_aggregator.joblib")

    comparison_records: list[dict[str, Any]] = []
    model_details: dict[str, Any] = {}

    # 1-4. Supervised models
    for name, (needs_scaling, estimator) in _build_supervised_models(scale_pos_weight, random_state).items():
        logger.info("Training fraud model: %s (smote=%s)", name, use_smote)
        prep = build_preprocessor(
            numeric_cols=FRAUD_NUM_MODEL_COLS,
            categorical_cols=FRAUD_CAT_MODEL_COLS,
            scale_numeric=needs_scaling,
            sparse_output=False,
        )
        pipe = _wrap_pipeline(prep, estimator, use_smote=use_smote, random_state=random_state)
        pipe.fit(X_train, y_train)

        val_probs = pipe.predict_proba(X_val)[:, 1]
        test_probs = pipe.predict_proba(X_test)[:, 1]

        opt_thr_f1 = select_optimal_threshold(y_val, val_probs, strategy="f1")
        opt_thr_fpr5 = select_optimal_threshold(y_val, val_probs, strategy="max_recall_at_fpr", max_fpr=0.05)

        val_metrics = compute_binary_metrics(y_val, val_probs, threshold=opt_thr_f1)
        test_metrics = compute_binary_metrics(y_test, test_probs, threshold=opt_thr_f1)
        test_metrics_fpr5 = compute_binary_metrics(y_test, test_probs, threshold=opt_thr_fpr5)

        joblib.dump(pipe, output_models_dir / f"fraud_{name}.joblib")

        comparison_records.append(
            {
                "model": name,
                "paradigm": "supervised",
                "val_pr_auc": val_metrics["pr_auc"],
                "val_roc_auc": val_metrics["roc_auc"],
                "tuned_threshold_f1": opt_thr_f1,
                **test_metrics,
            }
        )
        model_details[name] = {
            "paradigm": "supervised",
            "tuned_threshold_f1": opt_thr_f1,
            "tuned_threshold_max_recall_fpr5": opt_thr_fpr5,
            "val_metrics": val_metrics,
            "test_metrics_f1_threshold": test_metrics,
            "test_metrics_fpr5_threshold": test_metrics_fpr5,
        }

    # 5. Unsupervised Isolation Forest (NO labels passed to fit!)
    logger.info("Training unsupervised Isolation Forest anomaly detector (no labels used)...")
    iso_prep = build_preprocessor(
        numeric_cols=FRAUD_NUM_MODEL_COLS,
        categorical_cols=FRAUD_CAT_MODEL_COLS,
        scale_numeric=True,
        sparse_output=False,
    )
    X_train_iso = iso_prep.fit_transform(X_train)
    X_val_iso = iso_prep.transform(X_val)
    X_test_iso = iso_prep.transform(X_test)

    iso_est = IsolationForest(
        n_estimators=150,
        contamination=float(np.clip(train_fraud_rate, 0.001, 0.5)),
        max_samples=min(20_000, len(X_train_iso)),
        n_jobs=-1,
        random_state=random_state,
    )
    iso_est.fit(X_train_iso)
    raw_train_scores = -iso_est.decision_function(X_train_iso)
    iso_scorer = IsolationForestScorer(
        estimator=iso_est,
        min_score=float(np.percentile(raw_train_scores, 1)),
        max_score=float(np.percentile(raw_train_scores, 99)),
    )
    val_iso_scores = iso_scorer.score_samples_normalized(X_val_iso)
    test_iso_scores = iso_scorer.score_samples_normalized(X_test_iso)

    iso_thr = select_optimal_threshold(y_val, val_iso_scores, strategy="f1")
    val_iso_metrics = compute_binary_metrics(y_val, val_iso_scores, threshold=iso_thr)
    test_iso_metrics = compute_binary_metrics(y_test, test_iso_scores, threshold=iso_thr)

    joblib.dump(
        {"preprocessor": iso_prep, "scorer": iso_scorer},
        output_models_dir / "fraud_isolation_forest.joblib",
    )
    comparison_records.append(
        {
            "model": "isolation_forest",
            "paradigm": "unsupervised",
            "val_pr_auc": val_iso_metrics["pr_auc"],
            "val_roc_auc": val_iso_metrics["roc_auc"],
            "tuned_threshold_f1": iso_thr,
            **test_iso_metrics,
        }
    )
    model_details["isolation_forest"] = {
        "paradigm": "unsupervised",
        "tuned_threshold_f1": iso_thr,
        "val_metrics": val_iso_metrics,
        "test_metrics_f1_threshold": test_iso_metrics,
    }

    comparison_df = build_comparison_table(comparison_records)
    comparison_df.to_csv(output_report_csv, index=False)

    # Select best supervised model by validation PR-AUC (never select by test!)
    sup_df = comparison_df[comparison_df["paradigm"] == "supervised"].sort_values(
        "val_pr_auc", ascending=False
    )
    best_model_name = str(sup_df.iloc[0]["model"])

    metadata: dict[str, Any] = {
        "pipeline": "fraud_detection",
        "dataset": "IEEE-CIS Fraud Detection (Labeled Train, Chronological Split)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": random_state,
        "use_smote": use_smote,
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "train_fraud_rate": round(train_fraud_rate, 6),
        "test_prevalence_pr_auc_baseline": round(float(y_test.mean()), 6),
        "numeric_features": FRAUD_NUM_MODEL_COLS,
        "categorical_features": FRAUD_CAT_MODEL_COLS,
        "best_model_by_val_pr_auc": best_model_name,
        "recommended_threshold": float(model_details[best_model_name]["tuned_threshold_f1"]),
        "models": model_details,
    }
    meta_path = output_models_dir / "fraud_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved fraud comparison CSV to %s and metadata to %s", output_report_csv, meta_path)
    return metadata


def predict_fraud_transaction(
    raw_df: pd.DataFrame,
    model_name: str | None = None,
    models_dir: Path = FRAUD_MODELS_DIR,
) -> pd.DataFrame:
    """Inference-only helper scoring raw transaction dicts/DataFrame rows."""
    meta_path = models_dir / "fraud_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Fraud model metadata not found at {meta_path}. Train models first.")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    chosen = model_name or metadata["best_model_by_val_pr_auc"]
    threshold = float(metadata["models"][chosen]["tuned_threshold_f1"])

    agg: FraudTrainFittedAggregator = joblib.load(models_dir / "fraud_aggregator.joblib")
    fe = agg.transform(engineer_fraud_features(raw_df))

    # Respect exact trained feature list & column order (incl. promoted V* features)
    expected_num = metadata["models"].get(chosen, {}).get("n_v_features", 0)
    if chosen == metadata.get("best_model_by_val_pr_auc") and expected_num > 0:
        model_cols = list(metadata["numeric_features"]) + list(metadata["categorical_features"])
    else:
        model_cols = list(FRAUD_ALL_MODEL_COLS)
    for col in model_cols:
        if col not in fe.columns:
            fe[col] = np.nan
    X = fe[model_cols]

    artifact = joblib.load(models_dir / f"fraud_{chosen}.joblib")
    if chosen == "isolation_forest":
        X_mat = artifact["preprocessor"].transform(X)
        probs = artifact["scorer"].score_samples_normalized(X_mat)
    else:
        probs = artifact.predict_proba(X)[:, 1]

    return pd.DataFrame(
        {
            "model": chosen,
            "fraud_probability": np.round(probs, 5),
            "threshold": threshold,
            "predicted_fraud": (probs >= threshold).astype(int),
            "risk_tier": [assign_fraud_risk_tier(float(p), threshold) for p in probs],
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate CardShield fraud models.")
    parser.add_argument("--max-train-rows", type=int, default=None, help="Optional cap for laptop RAM.")
    parser.add_argument("--use-smote", action="store_true", help="Apply SMOTE strictly inside train pipeline.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_df, val_df, test_df, agg = load_or_prepare_fraud_splits(max_train_rows=args.max_train_rows)
    meta = train_and_evaluate_fraud(train_df, val_df, test_df, agg, use_smote=args.use_smote)
    print(f"Best model (by val PR-AUC): {meta['best_model_by_val_pr_auc']}")
    print(f"Comparison report saved to: {REPORTS_DIR / 'fraud_model_comparison.csv'}")


if __name__ == "__main__":
    main()
