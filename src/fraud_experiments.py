"""Caveat 1: Reproducible, leak-free experiments to improve & validate Fraud Detection.

Compares the existing baseline (200k train rows, core features only) against:
  - Full chronological training split (all 413,378 rows)
  - Train-only pruned/selected subsets of V1-V339 (missingness, correlation
    deduplication, and train-only univariate ranking — ZERO val/test leakage!)
  - Regularized XGBoost with native NaN handling and validation early stopping
  - Random Forest on the winning feature set for model-family comparison

Every experiment uses the EXACT SAME untouched chronological validation
(88,581 rows) and test (88,581 rows) partitions ordered by TransactionDT.

Usage:
    python -m src.fraud_experiments
"""

from __future__ import annotations

import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from src.config import (
    IEEE_TRAIN_IDENTITY,
    IEEE_TRAIN_TRANSACTION,
    MODELS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    configure_logging,
)
from src.evaluation import compute_binary_metrics, select_optimal_threshold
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

logger = configure_logging("cardshield.fraud_experiments")

V_COLS = [f"V{i}" for i in range(1, 340)]
CORE_NUM_COLS = FRAUD_NUMERIC_FEATURES + FRAUD_AGG_FEATURES
CORE_CAT_COLS = FRAUD_CATEGORICAL_FEATURES
FRAUD_MODELS_DIR = MODELS_DIR / "fraud"


def _rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)


def load_core_and_split() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Load ONLY core + identity columns, split chronologically, and return audit dicts.

    Memory-safe for 8 GB laptops (~150 MB RAM instead of 2+ GB).
    """
    t0 = time.perf_counter()
    rss_start = _rss_mb()

    tx_core_cols = ["TransactionID", "isFraud"] + [
        c for c in FRAUD_RAW_INPUT_COLS if c not in {"DeviceType", "id_01"}
    ]
    tx = pd.read_csv(IEEE_TRAIN_TRANSACTION, usecols=tx_core_cols, dtype={"isFraud": "int8"}, low_memory=False)
    ident = pd.read_csv(
        IEEE_TRAIN_IDENTITY,
        usecols=["TransactionID", "DeviceType", "id_01"],
        dtype={"id_01": "float32"},
        low_memory=False,
    )
    merged = downcast_numeric(tx.merge(ident, on="TransactionID", how="left"))
    del tx, ident
    gc.collect()

    train_raw, val_raw, test_raw = chronological_split(
        merged, time_col="TransactionDT", tie_breaker_col="TransactionID"
    )
    assert_no_temporal_leakage(train_raw, val_raw, test_raw, time_col="TransactionDT")
    del merged
    gc.collect()

    df_mb = round(
        (train_raw.memory_usage(deep=True).sum() + val_raw.memory_usage(deep=True).sum() + test_raw.memory_usage(deep=True).sum()) / (1024 * 1024),
        1,
    )
    load_audit = {
        "rows_loaded": int(len(train_raw) + len(val_raw) + len(test_raw)),
        "core_columns_loaded": int(train_raw.shape[1]),
        "v_columns_screened_in_batches": len(V_COLS),
        "core_dataframes_memory_mb_float32": df_mb,
        "process_rss_start_mb": rss_start,
        "process_rss_after_core_load_mb": _rss_mb(),
        "load_time_sec": round(time.perf_counter() - t0, 2),
    }
    split_audit = {
        "train_rows_full": int(len(train_raw)),
        "val_rows": int(len(val_raw)),
        "test_rows": int(len(test_raw)),
        "train_fraud_rate": round(float(train_raw["isFraud"].mean()), 6),
        "val_fraud_rate": round(float(val_raw["isFraud"].mean()), 6),
        "test_fraud_rate": round(float(test_raw["isFraud"].mean()), 6),
        "train_dt_range": [int(train_raw["TransactionDT"].min()), int(train_raw["TransactionDT"].max())],
        "val_dt_range": [int(val_raw["TransactionDT"].min()), int(val_raw["TransactionDT"].max())],
        "test_dt_range": [int(test_raw["TransactionDT"].min()), int(test_raw["TransactionDT"].max())],
        "id_overlap_check": {
            "train_val": int(len(set(train_raw["TransactionID"]) & set(val_raw["TransactionID"]))),
            "train_test": int(len(set(train_raw["TransactionID"]) & set(test_raw["TransactionID"]))),
            "val_test": int(len(set(val_raw["TransactionID"]) & set(test_raw["TransactionID"]))),
        },
    }
    return train_raw, val_raw, test_raw, load_audit, split_audit


def screen_v_features_low_ram(
    train_ids: set[int],
    train_id_to_y: dict[int, int],
    max_missing_frac: float = 0.80,
    corr_threshold: float = 0.98,
    batch_size: int = 57,
    sample_size: int = 50_000,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Screen all 339 V* columns in small batches using TRAIN rows only (low RAM).

    Never touches validation or test rows.
    """
    t0 = time.perf_counter()
    # Deterministic sample of train TransactionIDs for correlation & AUC ranking
    rng = np.random.default_rng(random_state)
    sorted_train_ids = np.array(sorted(train_ids), dtype=np.int64)
    sample_ids = set(rng.choice(sorted_train_ids, size=min(sample_size, len(sorted_train_ids)), replace=False).tolist())

    kept_quality: list[tuple[str, float]] = []
    dropped_miss = 0
    dropped_const = 0
    sample_frames: dict[str, pd.Series] = {}
    sample_id_order: list[int] | None = None
    sample_y_arr: np.ndarray | None = None

    for start in range(0, len(V_COLS), batch_size):
        batch = V_COLS[start : start + batch_size]
        dtype_map = {c: "float32" for c in batch}
        chunk_df = pd.read_csv(IEEE_TRAIN_TRANSACTION, usecols=["TransactionID"] + batch, dtype=dtype_map, low_memory=False)
        tr_mask = chunk_df["TransactionID"].isin(train_ids)
        tr_chunk = chunk_df.loc[tr_mask]
        samp_chunk = tr_chunk.loc[tr_chunk["TransactionID"].isin(sample_ids)].sort_values("TransactionID")

        if sample_id_order is None:
            sample_id_order = samp_chunk["TransactionID"].tolist()
            sample_y_arr = np.array([train_id_to_y[tid] for tid in sample_id_order], dtype=int)

        for col in batch:
            m_frac = float(tr_chunk[col].isna().mean())
            if m_frac > max_missing_frac:
                dropped_miss += 1
                continue
            if tr_chunk[col].nunique(dropna=True) <= 1:
                dropped_const += 1
                continue
            kept_quality.append((col, m_frac))
            sample_frames[col] = samp_chunk[col].reset_index(drop=True)

        del chunk_df, tr_chunk, samp_chunk
        gc.collect()

    assert sample_y_arr is not None
    # Correlation deduplication on train sample only
    sample_df = pd.DataFrame(sample_frames)
    filled = sample_df.fillna(sample_df.median())
    corr = filled.corr().abs().fillna(0.0)

    ordered = [c for c, _ in sorted(kept_quality, key=lambda x: (x[1], x[0]))]
    pruned: list[str] = []
    dropped_corr = 0
    for col in ordered:
        if any(float(corr.loc[col, k]) > corr_threshold for k in pruned):
            dropped_corr += 1
        else:
            pruned.append(col)

    # Train-only univariate ROC-AUC lift ranking
    scores: list[tuple[str, float]] = []
    for col in pruned:
        vals = filled[col].to_numpy(dtype=float)
        if np.std(vals) == 0:
            scores.append((col, 0.0))
        else:
            auc = roc_auc_score(sample_y_arr, vals)
            scores.append((col, abs(auc - 0.5)))
    scores.sort(key=lambda item: item[1], reverse=True)
    ranked_v = [c for c, _ in scores]

    del sample_frames, sample_df, filled, corr
    gc.collect()

    return {
        "total_v_candidates": len(V_COLS),
        "dropped_missing_gt_80pct": dropped_miss,
        "dropped_constant": dropped_const,
        "dropped_collinear_gt_0_98": dropped_corr,
        "surviving_pruned_v_count": len(ranked_v),
        "ranked_v_features": ranked_v,
        "top_15_v_by_train_auc_lift": [
            {"feature": c, "train_auc_abs_lift": round(s, 4)} for c, s in scores[:15]
        ],
        "selection_time_sec": round(time.perf_counter() - t0, 2),
        "selection_sample_rows": int(len(sample_y_arr)),
    }


def load_selected_v_columns(selected_v: list[str]) -> pd.DataFrame:
    """Load ONLY the chosen V* columns (float32) indexed by TransactionID."""
    if not selected_v:
        return pd.DataFrame()
    dtype_map = {c: "float32" for c in selected_v}
    return pd.read_csv(
        IEEE_TRAIN_TRANSACTION,
        usecols=["TransactionID"] + selected_v,
        dtype=dtype_map,
        low_memory=False,
    )


def _build_native_nan_xgb_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Pass numeric NaNs straight to XGBoost (learns missingness split directions)."""
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=10),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", list(numeric_cols)),
            ("cat", cat_pipe, list(categorical_cols)),
        ],
        remainder="drop",
    )


def _eval_and_record(
    exp_name: str,
    model_family: str,
    description: str,
    n_train: int,
    num_cols: list[str],
    cat_cols: list[str],
    y_val: np.ndarray,
    val_probs: np.ndarray,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    fit_sec: float,
    rss_before_mb: float,
    rss_peak_after_mb: float,
) -> dict[str, Any]:
    thr_f1 = select_optimal_threshold(y_val, val_probs, strategy="f1")
    thr_fpr5 = select_optimal_threshold(y_val, val_probs, strategy="max_recall_at_fpr", max_fpr=0.05)
    val_m = compute_binary_metrics(y_val, val_probs, threshold=thr_f1)
    test_m = compute_binary_metrics(y_test, test_probs, threshold=thr_f1)
    test_fpr5 = compute_binary_metrics(y_test, test_probs, threshold=thr_fpr5)

    logger.info(
        "[%s] val_pr_auc=%.4f | test_pr_auc=%.4f | test_roc_auc=%.4f | F1=%.4f | P=%.4f | R=%.4f | FPR=%.4f | %.1fs",
        exp_name,
        val_m["pr_auc"],
        test_m["pr_auc"],
        test_m["roc_auc"],
        test_m["f1"],
        test_m["precision"],
        test_m["recall"],
        test_m["fpr"],
        fit_sec,
    )
    return {
        "experiment": exp_name,
        "model_family": model_family,
        "description": description,
        "n_train_rows": int(n_train),
        "n_numeric_features": len(num_cols),
        "n_categorical_features": len(cat_cols),
        "n_total_raw_features": len(num_cols) + len(cat_cols),
        "fit_time_sec": round(fit_sec, 2),
        "rss_before_mb": rss_before_mb,
        "rss_after_mb": rss_peak_after_mb,
        "rss_delta_mb": round(rss_peak_after_mb - rss_before_mb, 1),
        "val_pr_auc": val_m["pr_auc"],
        "val_roc_auc": val_m["roc_auc"],
        "tuned_threshold_f1": thr_f1,
        "tuned_threshold_fpr5": thr_fpr5,
        "val_metrics": val_m,
        "test_metrics_f1": test_m,
        "test_metrics_fpr5": test_fpr5,
    }


def _train_xgb_pipeline(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    native_nan: bool = False,
    xgb_params: dict[str, Any] | None = None,
    use_early_stopping: bool = False,
) -> tuple[Pipeline, float, float, float]:
    rss_before = _rss_mb()
    t0 = time.perf_counter()

    if native_nan:
        prep = _build_native_nan_xgb_preprocessor(num_cols, cat_cols)
    else:
        prep = build_preprocessor(num_cols, cat_cols, scale_numeric=False, sparse_output=False)

    pos = int(y_train.sum())
    neg = int(len(y_train) - pos)
    params: dict[str, Any] = {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": neg / pos,
        "tree_method": "hist",
        "eval_metric": "aucpr",
        "n_jobs": -1,
        "random_state": RANDOM_SEED,
    }
    if xgb_params:
        params.update(xgb_params)

    if use_early_stopping:
        X_tr_mat = prep.fit_transform(X_train).astype("float32")
        X_va_mat = prep.transform(X_val).astype("float32")
        est = XGBClassifier(**params, early_stopping_rounds=50)
        est.fit(X_tr_mat, y_train, eval_set=[(X_va_mat, y_val)], verbose=False)
        pipe = Pipeline(steps=[("preprocessor", prep), ("model", est)])
        del X_tr_mat, X_va_mat
    else:
        est = XGBClassifier(**params)
        pipe = Pipeline(steps=[("preprocessor", prep), ("model", est)])
        pipe.fit(X_train, y_train)

    fit_sec = time.perf_counter() - t0
    rss_after = _rss_mb()
    gc.collect()
    return pipe, fit_sec, rss_before, rss_after


def run_experiments() -> dict[str, Any]:
    train_raw, val_raw, test_raw, load_audit, split_audit = load_core_and_split()

    y_train = train_raw["isFraud"].astype(int).to_numpy()
    y_val = val_raw["isFraud"].astype(int).to_numpy()
    y_test = test_raw["isFraud"].astype(int).to_numpy()

    # Build train-only TransactionID lookup before dropping raw refs
    train_id_to_y = dict(zip(train_raw["TransactionID"].tolist(), y_train.tolist()))
    train_ids = set(train_id_to_y.keys())

    # Feature engineering on core columns
    logger.info("Running stateless feature engineering on core columns...")
    train_fe = engineer_fraud_features(train_raw)
    val_fe = engineer_fraud_features(val_raw)
    test_fe = engineer_fraud_features(test_raw)
    del train_raw, val_raw, test_raw
    gc.collect()

    # Separate aggregator for Exp 0 (200k subset) vs. Full 413k so ZERO leakage!
    c_cols = CORE_NUM_COLS + CORE_CAT_COLS
    base_cols_needed = [c for c in c_cols if c not in FRAUD_AGG_FEATURES] + ["TransactionID"]
    train_200k_fe = train_fe.tail(200_000).reset_index(drop=True)
    y_train_200k = train_200k_fe["isFraud"].astype(int).to_numpy()
    agg_200k = FraudTrainFittedAggregator().fit(train_200k_fe)
    tr200_agg = agg_200k.transform(train_200k_fe[base_cols_needed])
    va200_agg = agg_200k.transform(val_fe[base_cols_needed])
    te200_agg = agg_200k.transform(test_fe[base_cols_needed])

    results: list[dict[str, Any]] = []
    candidate_paths: dict[str, tuple[Path, list[str], list[str], str]] = {}
    tmp_dir = MODELS_DIR / "fraud" / "_exp_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # EXP 0: Existing baseline (200k, core 45 features, median imputer)
    pipe0, t0, rb0, ra0 = _train_xgb_pipeline(
        tr200_agg[c_cols], y_train_200k, va200_agg[c_cols], y_val,
        CORE_NUM_COLS, CORE_CAT_COLS, native_nan=False,
    )
    results.append(
        _eval_and_record(
            "exp0_baseline_200k_core", "xgboost",
            "Existing baseline: 200k train rows, core+engineered features only, no V*",
            len(tr200_agg), CORE_NUM_COLS, CORE_CAT_COLS,
            y_val, pipe0.predict_proba(va200_agg[c_cols])[:, 1],
            y_test, pipe0.predict_proba(te200_agg[c_cols])[:, 1],
            t0, rb0, ra0,
        )
    )
    del tr200_agg, va200_agg, te200_agg, train_200k_fe, pipe0, agg_200k
    gc.collect()

    # Full 413k aggregator (strictly fitted on full train_fe)
    agg_full = FraudTrainFittedAggregator().fit(train_fe)
    train_fe = agg_full.transform(train_fe)
    val_fe = agg_full.transform(val_fe)
    test_fe = agg_full.transform(test_fe)

    # EXP 1: Full 413k rows, core 45 features only (pure row-count effect!)
    pipe1, t1, rb1, ra1 = _train_xgb_pipeline(
        train_fe[c_cols], y_train, val_fe[c_cols], y_val,
        CORE_NUM_COLS, CORE_CAT_COLS, native_nan=False,
    )
    results.append(
        _eval_and_record(
            "exp1_full_413k_core", "xgboost",
            "Full 413,378 train rows, core+engineered features only, no V*",
            len(train_fe), CORE_NUM_COLS, CORE_CAT_COLS,
            y_val, pipe1.predict_proba(val_fe[c_cols])[:, 1],
            y_test, pipe1.predict_proba(test_fe[c_cols])[:, 1],
            t1, rb1, ra1,
        )
    )
    p1 = tmp_dir / "exp1.joblib"
    joblib.dump(pipe1, p1)
    candidate_paths["exp1_full_413k_core"] = (p1, list(CORE_NUM_COLS), list(CORE_CAT_COLS), "xgboost")
    del pipe1
    gc.collect()

    # Low-RAM batched, strictly train-only V1-V339 screening
    logger.info("Screening V1-V339 in batches strictly on 413,378 train rows...")
    v_audit = screen_v_features_low_ram(train_ids, train_id_to_y)
    ranked_v = v_audit["ranked_v_features"]
    logger.info(
        "V* audit: %d total -> dropped %d (>80%% null), %d (const), %d (|r|>0.98) -> %d kept",
        v_audit["total_v_candidates"],
        v_audit["dropped_missing_gt_80pct"],
        v_audit["dropped_constant"],
        v_audit["dropped_collinear_gt_0_98"],
        v_audit["surviving_pruned_v_count"],
    )

    # Load only surviving pruned V* columns once (float32) & join by TransactionID
    logger.info("Loading %d surviving non-redundant V* columns (float32)...", len(ranked_v))
    v_df = load_selected_v_columns(ranked_v)
    train_v = train_fe[["TransactionID"]].merge(v_df, on="TransactionID", how="left").drop(columns=["TransactionID"])
    val_v = val_fe[["TransactionID"]].merge(v_df, on="TransactionID", how="left").drop(columns=["TransactionID"])
    test_v = test_fe[["TransactionID"]].merge(v_df, on="TransactionID", how="left").drop(columns=["TransactionID"])
    del v_df
    gc.collect()

    # Trim train_fe/val_fe/test_fe strictly to core modeling columns before concat
    tr_core = train_fe[c_cols].reset_index(drop=True)
    va_core = val_fe[c_cols].reset_index(drop=True)
    te_core = test_fe[c_cols].reset_index(drop=True)
    del train_fe, val_fe, test_fe
    gc.collect()

    # EXP 2-4: Full 413k + top-40, top-80, and ALL pruned non-redundant V* features
    v_configs = [
        ("exp2_full_413k_core_plus_v40", ranked_v[:40], "Full 413k + top 40 train-selected V* features"),
        ("exp3_full_413k_core_plus_v80", ranked_v[:80], "Full 413k + top 80 train-selected V* features"),
        ("exp4_full_413k_core_plus_v_pruned", ranked_v, f"Full 413k + all {len(ranked_v)} non-redundant V* features"),
    ]
    for exp_name, v_subset, desc in v_configs:
        num_c = CORE_NUM_COLS + v_subset
        X_tr = pd.concat([tr_core, train_v[v_subset].reset_index(drop=True)], axis=1)
        X_va = pd.concat([va_core, val_v[v_subset].reset_index(drop=True)], axis=1)
        X_te = pd.concat([te_core, test_v[v_subset].reset_index(drop=True)], axis=1)
        pipe, sec, rb, ra = _train_xgb_pipeline(
            X_tr, y_train, X_va, y_val, num_c, CORE_CAT_COLS, native_nan=True,
        )
        results.append(
            _eval_and_record(
                exp_name, "xgboost", desc,
                len(X_tr), num_c, CORE_CAT_COLS,
                y_val, pipe.predict_proba(X_va)[:, 1],
                y_test, pipe.predict_proba(X_te)[:, 1],
                sec, rb, ra,
            )
        )
        p_out = tmp_dir / f"{exp_name}.joblib"
        joblib.dump(pipe, p_out)
        candidate_paths[exp_name] = (p_out, list(num_c), list(CORE_CAT_COLS), "xgboost")
        del X_tr, X_va, X_te, pipe
        gc.collect()

    # Pick winning feature set strictly by VALIDATION PR-AUC
    best_feat_exp = max(results[1:], key=lambda r: r["val_pr_auc"])["experiment"]
    _, win_num_cols, win_cat_cols, _ = candidate_paths[best_feat_exp]
    win_v_cols = [c for c in win_num_cols if c.startswith("V")]
    logger.info("Winning feature set by validation PR-AUC: %s (%d V* features)", best_feat_exp, len(win_v_cols))

    X_tr_win = pd.concat([tr_core, train_v[win_v_cols].reset_index(drop=True)], axis=1) if win_v_cols else tr_core
    X_va_win = pd.concat([va_core, val_v[win_v_cols].reset_index(drop=True)], axis=1) if win_v_cols else va_core
    X_te_win = pd.concat([te_core, test_v[win_v_cols].reset_index(drop=True)], axis=1) if win_v_cols else te_core
    del train_v, val_v, test_v
    gc.collect()

    # EXP 5: Regularized + early-stopped XGBoost on winning feature set
    tuned_params = {
        "n_estimators": 1000,
        "max_depth": 7,
        "learning_rate": 0.03,
        "min_child_weight": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.65,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
    }
    pipe5, t5, rb5, ra5 = _train_xgb_pipeline(
        X_tr_win, y_train, X_va_win, y_val,
        win_num_cols, win_cat_cols, native_nan=True,
        xgb_params=tuned_params, use_early_stopping=True,
    )
    exp5_res = _eval_and_record(
        "exp5_full_413k_tuned_xgb_earlystop", "xgboost",
        f"Regularized XGBoost + val early stopping (best_iter={pipe5.named_steps['model'].best_iteration}) on {best_feat_exp} features",
        len(X_tr_win), win_num_cols, win_cat_cols,
        y_val, pipe5.predict_proba(X_va_win)[:, 1],
        y_test, pipe5.predict_proba(X_te_win)[:, 1],
        t5, rb5, ra5,
    )
    exp5_res["best_iteration"] = int(pipe5.named_steps["model"].best_iteration)
    results.append(exp5_res)
    p5 = tmp_dir / "exp5.joblib"
    joblib.dump(pipe5, p5)
    candidate_paths["exp5_full_413k_tuned_xgb_earlystop"] = (p5, list(win_num_cols), list(win_cat_cols), "xgboost")
    del pipe5
    gc.collect()

    # EXP 6: Memory-safe Random Forest on winning feature set (max_samples=200k per tree across all 413k rows)
    rss_rf_b = _rss_mb()
    t_rf = time.perf_counter()
    rf_prep = build_preprocessor(win_num_cols, win_cat_cols, scale_numeric=False, sparse_output=False)
    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", rf_prep),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=14,
                    min_samples_leaf=20,
                    max_samples=200_000,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )
    rf_pipe.fit(X_tr_win, y_train)
    rf_sec = time.perf_counter() - t_rf
    rss_rf_a = _rss_mb()
    results.append(
        _eval_and_record(
            "exp6_full_413k_random_forest", "random_forest",
            f"Random Forest (all 413k rows, max_samples=200k/tree) on {best_feat_exp} features",
            len(X_tr_win), win_num_cols, win_cat_cols,
            y_val, rf_pipe.predict_proba(X_va_win)[:, 1],
            y_test, rf_pipe.predict_proba(X_te_win)[:, 1],
            rf_sec, rss_rf_b, rss_rf_a,
        )
    )
    p6 = tmp_dir / "exp6.joblib"
    joblib.dump(rf_pipe, p6)
    candidate_paths["exp6_full_413k_random_forest"] = (p6, list(win_num_cols), list(win_cat_cols), "random_forest")
    del rf_pipe, X_tr_win, X_va_win, X_te_win, tr_core, va_core, te_core
    gc.collect()

    # Select overall winner STRICTLY by validation PR-AUC
    winner = max(results, key=lambda r: r["val_pr_auc"])
    win_name = winner["experiment"]
    baseline = results[0]
    delta_val_pr = round(winner["val_pr_auc"] - baseline["val_pr_auc"], 4)
    delta_test_pr = round(winner["test_metrics_f1"]["pr_auc"] - baseline["test_metrics_f1"]["pr_auc"], 4)
    improved_meaningfully = delta_val_pr >= 0.005

    logger.info(
        "WINNER by val PR-AUC: %s | val PR-AUC=%.4f (delta %+.4f vs exp0) | test PR-AUC=%.4f (delta %+.4f)",
        win_name, winner["val_pr_auc"], delta_val_pr, winner["test_metrics_f1"]["pr_auc"], delta_test_pr,
    )

    saved_v_cols: list[str] = []
    if improved_meaningfully and win_name in candidate_paths:
        src_path, w_num, w_cat, canonical_name = candidate_paths[win_name]
        saved_v_cols = [c for c in w_num if c.startswith("V")]
        win_pipe = joblib.load(src_path)
        FRAUD_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(agg_full, FRAUD_MODELS_DIR / "fraud_aggregator.joblib")
        joblib.dump(win_pipe, FRAUD_MODELS_DIR / f"fraud_{canonical_name}.joblib")

        meta_path = FRAUD_MODELS_DIR / "fraud_metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        meta["trained_at_utc"] = datetime.now(timezone.utc).isoformat()
        meta["split_sizes"] = {
            "train": split_audit["train_rows_full"],
            "val": split_audit["val_rows"],
            "test": split_audit["test_rows"],
        }
        meta["train_fraud_rate"] = split_audit["train_fraud_rate"]
        meta["test_prevalence_pr_auc_baseline"] = split_audit["test_fraud_rate"]
        meta["numeric_features"] = w_num
        meta["categorical_features"] = w_cat
        meta["selected_v_features"] = saved_v_cols
        meta["best_model_by_val_pr_auc"] = canonical_name
        meta["best_experiment_name"] = win_name
        meta["recommended_threshold"] = winner["tuned_threshold_f1"]
        meta.setdefault("models", {})
        meta["models"][canonical_name] = {
            "paradigm": "supervised",
            "experiment": win_name,
            "n_train_rows": winner["n_train_rows"],
            "n_v_features": len(saved_v_cols),
            "tuned_threshold_f1": winner["tuned_threshold_f1"],
            "tuned_threshold_max_recall_fpr5": winner["tuned_threshold_fpr5"],
            "val_metrics": winner["val_metrics"],
            "test_metrics_f1_threshold": winner["test_metrics_f1"],
            "test_metrics_fpr5_threshold": winner["test_metrics_fpr5"],
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        comp_path = REPORTS_DIR / "fraud_model_comparison.csv"
        if comp_path.exists():
            comp_df = pd.read_csv(comp_path)
            comp_df = comp_df[comp_df["model"] != canonical_name]
            new_row = {
                "model": canonical_name,
                "paradigm": "supervised",
                "val_pr_auc": winner["val_pr_auc"],
                "val_roc_auc": winner["val_roc_auc"],
                "tuned_threshold_f1": winner["tuned_threshold_f1"],
                **winner["test_metrics_f1"],
            }
            comp_df = pd.concat([comp_df, pd.DataFrame([new_row])], ignore_index=True)
            comp_df = comp_df.sort_values("pr_auc", ascending=False).reset_index(drop=True)
            comp_df.to_csv(comp_path, index=False)

        logger.info("Promoted %s -> models/fraud/fraud_%s.joblib (%d V* features)", win_name, canonical_name, len(saved_v_cols))

    # Clean temporary experiment artifacts
    for p, _, _, _ in candidate_paths.values():
        if p.exists():
            p.unlink()
    if tmp_dir.exists():
        tmp_dir.rmdir()

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "load_audit": load_audit,
        "split_audit": split_audit,
        "v_feature_selection_audit": v_audit,
        "experiments": results,
        "selection_summary": {
            "baseline_experiment": "exp0_baseline_200k_core",
            "winner_experiment": win_name,
            "val_pr_auc_delta": delta_val_pr,
            "test_pr_auc_delta": delta_test_pr,
            "promoted_new_model": improved_meaningfully,
            "selected_v_features_count": len(saved_v_cols),
        },
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_out = REPORTS_DIR / "fraud_experiments.json"
    md_out = REPORTS_DIR / "fraud_experiments.md"
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# CardShield — Caveat 1: Fraud Model Improvement Experiments",
        "",
        f"- **Full dataset screened:** `{load_audit['rows_loaded']:,}` rows (`core DF = {load_audit['core_dataframes_memory_mb_float32']} MB` as `float32`, `339` `V*` screened in low-RAM batches)",
        f"- **Chronological split:** Train `{split_audit['train_rows_full']:,}` / Val `{split_audit['val_rows']:,}` / Test `{split_audit['test_rows']:,}` (ID overlaps: `0`)",
        f"- **Train-only `V1–V339` pruning:** `{v_audit['total_v_candidates']}` → dropped `{v_audit['dropped_missing_gt_80pct']}` (`>80%` null), `{v_audit['dropped_constant']}` (constant), `{v_audit['dropped_collinear_gt_0_98']}` (`|r|>0.98`) → **`{v_audit['surviving_pruned_v_count']}` non-redundant features**",
        f"- **Winner (by Val PR-AUC):** `{win_name}` (`ΔVal PR-AUC = {delta_val_pr:+.4f}`, `ΔTest PR-AUC = {delta_test_pr:+.4f}`, promoted: `{improved_meaningfully}`)",
        "",
        "| Experiment | Train Rows | Raw Feats | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Thr | Precision | Recall | F1 | FPR | Fit (s) | RSS After (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        tm = r["test_metrics_f1"]
        md_lines.append(
            f"| `{r['experiment']}` | {r['n_train_rows']:,} | {r['n_total_raw_features']} | "
            f"{r['val_pr_auc']:.4f} | {tm['pr_auc']:.4f} | {tm['roc_auc']:.4f} | "
            f"{r['tuned_threshold_f1']:.2f} | {tm['precision']:.4f} | {tm['recall']:.4f} | "
            f"{tm['f1']:.4f} | {tm['fpr']:.4f} | {r['fit_time_sec']:.1f} | {r['rss_after_mb']:.1f} |"
        )
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    logger.info("Saved experiment reports to %s and %s", json_out, md_out)
    return report


if __name__ == "__main__":
    run_experiments()
