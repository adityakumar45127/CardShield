"""Unit tests for Phase 4 splitting, leakage checks, preprocessing, and feature engineering."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import PROJECT_ROOT
from src.feature_engineering import (
    CREDIT_CATEGORICAL_FEATURES,
    CREDIT_NUMERIC_FEATURES,
    FRAUD_AGG_FEATURES,
    FRAUD_CATEGORICAL_FEATURES,
    FRAUD_NUMERIC_FEATURES,
    FraudTrainFittedAggregator,
    engineer_credit_features,
    engineer_fraud_features,
)
from src.preprocessing import (
    assert_no_temporal_leakage,
    build_preprocessor,
    chronological_split,
    identify_high_missing_cols,
    stratified_split,
)


def test_chronological_split_and_leakage_guard() -> None:
    """Chronological split orders by time and catches injected leakage."""
    df = pd.DataFrame(
        {
            "TransactionID": np.arange(100),
            "TransactionDT": np.arange(100)[::-1] * 100,  # reversed intentionally
            "isFraud": [0, 1] * 50,
        }
    )
    train, val, test = chronological_split(df, time_col="TransactionDT", train_frac=0.70, val_frac=0.15)
    assert len(train) == 70
    assert len(val) == 15
    assert len(test) == 15
    assert train["TransactionDT"].max() <= val["TransactionDT"].min()
    assert val["TransactionDT"].max() <= test["TransactionDT"].min()

    # Injecting a past timestamp into val must fail the leakage assertion
    bad_val = val.copy()
    bad_val.iloc[0, bad_val.columns.get_loc("TransactionDT")] = train["TransactionDT"].min()
    with pytest.raises(ValueError, match="Temporal leakage"):
        assert_no_temporal_leakage(train, bad_val, test, time_col="TransactionDT")


def test_chronological_split_with_embargo() -> None:
    """Embargo drops boundary rows within embargo_seconds after split cutoffs."""
    df = pd.DataFrame(
        {
            "TransactionID": np.arange(100),
            "TransactionDT": np.arange(100) * 100,
            "isFraud": [0] * 100,
        }
    )
    train, val, test = chronological_split(df, embargo_seconds=250)
    assert val["TransactionDT"].min() >= train["TransactionDT"].max() + 250
    assert test["TransactionDT"].min() >= val["TransactionDT"].max() + 250


def test_stratified_split_preserves_target_ratio() -> None:
    """Stratified split preserves class proportions cleanly."""
    df = pd.DataFrame({"x": np.arange(100), "y": [0] * 80 + [1] * 20})
    tr, va, te = stratified_split(df, target_col="y", train_frac=0.70, val_frac=0.15)
    assert len(tr) == 70 and len(va) == 15 and len(te) == 15
    assert abs(tr["y"].mean() - 0.20) <= 0.02


def test_fraud_feature_engineering_and_train_only_aggregator() -> None:
    """Fraud features obey exact schema and aggregator fits strictly on train."""
    raw = pd.DataFrame(
        {
            "TransactionAmt": [100.0, 200.50, 50.0, 99999.0],
            "TransactionDT": [3600, 7200, 86400, 90000],
            "ProductCD": ["W", "W", "C", "W"],
            "card1": [1000, 1000, 2000, 9999],
            "card4": ["visa", "visa", "mastercard", "discover"],
            "P_emaildomain": ["gmail.com", "gmail.com", None, "yahoo.com"],
            "R_emaildomain": ["gmail.com", "hotmail.com", None, None],
            "DeviceType": [None, "mobile", "desktop", None],
            "id_01": [None, -5.0, -1.0, None],
        }
    )
    fe = engineer_fraud_features(raw)
    for col in FRAUD_NUMERIC_FEATURES + FRAUD_CATEGORICAL_FEATURES:
        assert col in fe.columns, f"Missing engineered fraud column: {col}"

    assert list(fe["tx_amt_is_whole"]) == [1, 0, 1, 1]
    assert list(fe["email_match_status"]) == ["match", "mismatch", "both_missing", "purchaser_only"]
    assert list(fe["has_identity_record"]) == [0, 1, 1, 0]

    train_part = fe.iloc[:3].copy()
    test_part = fe.iloc[3:].copy()
    agg = FraudTrainFittedAggregator().fit(train_part)
    # Outlier 99999.0 in test MUST NOT alter train-fitted global mean
    assert agg.global_amt_mean_ < 1000.0
    transformed_test = agg.transform(test_part)
    for col in FRAUD_AGG_FEATURES:
        assert col in transformed_test.columns
    # Unseen card1=9999 maps cleanly to 0.0 frequency
    assert float(transformed_test["card1_train_freq"].iloc[0]) == 0.0
    assert float(transformed_test["tx_amt_zscore_by_product"].iloc[0]) > 100.0


def test_credit_feature_engineering_edge_cases() -> None:
    """Credit feature engineering handles zero limit, negative bills, and undocumented codes."""
    raw = pd.DataFrame(
        [
            {
                "LIMIT_BAL": 0,  # zero-limit edge case
                "SEX": 2,
                "EDUCATION": 0,  # undocumented
                "MARRIAGE": 0,   # undocumented
                "AGE": 30,
                "PAY_0": 2,
                "PAY_2": 1,
                "PAY_3": 0,
                "PAY_4": -1,
                "PAY_5": -2,
                "PAY_6": -1,
                "BILL_AMT1": 5000,
                "BILL_AMT2": -100,  # negative bill edge case
                "BILL_AMT3": 1000,
                "BILL_AMT4": 0,
                "BILL_AMT5": 500,
                "BILL_AMT6": 200,
                "PAY_AMT1": 0,
                "PAY_AMT2": 100,
                "PAY_AMT3": 0,
                "PAY_AMT4": 0,
                "PAY_AMT5": 50,
                "PAY_AMT6": 20,
            }
        ]
    )
    fe = engineer_credit_features(raw)
    for col in CREDIT_NUMERIC_FEATURES + CREDIT_CATEGORICAL_FEATURES:
        assert col in fe.columns, f"Missing credit column: {col}"
    assert "SEX" not in CREDIT_NUMERIC_FEATURES and "SEX" not in CREDIT_CATEGORICAL_FEATURES
    assert int(fe.loc[0, "education_undocumented_flag"]) == 1
    assert fe.loc[0, "education_clean"] == "4"
    assert int(fe.loc[0, "marriage_undocumented_flag"]) == 1
    assert fe.loc[0, "marriage_clean"] == "3"
    assert int(fe.loc[0, "months_delayed_1plus"]) == 2
    assert int(fe.loc[0, "months_delayed_2plus"]) == 1
    assert int(fe.loc[0, "any_revolving_zero_flag"]) == 1
    assert int(fe.loc[0, "any_no_use_neg2_flag"]) == 1
    assert not np.isinf(fe[CREDIT_NUMERIC_FEATURES].to_numpy()).any()
    assert not np.isnan(fe[CREDIT_NUMERIC_FEATURES].to_numpy()).any()


def test_preprocessor_handles_unseen_categories_and_missing_cols() -> None:
    """ColumnTransformer handles unseen test categories and identifies sparse train cols."""
    train = pd.DataFrame({"num": [1.0, 2.0, np.nan, 4.0], "cat": ["a", "a", "b", "b"]})
    # Expand rows to verify min_frequency cleanly
    train = pd.concat([train] * 6, ignore_index=True)
    test = pd.DataFrame({"num": [np.nan, 5.0], "cat": ["unseen_val", "a"]})

    prep = build_preprocessor(["num"], ["cat"], scale_numeric=True, sparse_output=False)
    x_tr = prep.fit_transform(train)
    x_te = prep.transform(test)
    assert x_tr.shape[1] == x_te.shape[1]
    assert not np.isnan(x_te).any()

    sparse_df = pd.DataFrame({"mostly_null": [None] * 19 + [1.0], "ok": np.arange(20)})
    assert identify_high_missing_cols(sparse_df, max_missing_frac=0.90) == ["mostly_null"]


def test_phase4_notebook_valid_json() -> None:
    """Notebook 02 must be valid nbformat 4 JSON."""
    nb_path = Path(PROJECT_ROOT) / "notebooks" / "02_fraud_feature_engineering.ipynb"
    assert nb_path.exists()
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 8
