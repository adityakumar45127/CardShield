"""Cached data and model-artifact loaders for the CardShield Streamlit dashboard.

Never fabricates dummy metrics or fake predictions. Missing artifacts return None
so pages render clear, actionable setup instructions instead of crashing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    IEEE_TRAIN_IDENTITY,
    IEEE_TRAIN_TRANSACTION,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    UCI_CREDIT_CSV,
    UCI_CREDIT_XLS,
)
from src.feature_engineering import FRAUD_RAW_INPUT_COLS, engineer_fraud_features


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_csv_if_exists(path_str: str) -> pd.DataFrame | None:
    path = Path(path_str)
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_fraud_analytics_sample(max_rows: int = 120_000) -> pd.DataFrame | None:
    """Load preprocessed fraud splits or a memory-safe sample from raw IEEE-CIS CSVs."""
    for name in ("fraud_test.parquet", "fraud_val.parquet", "fraud_train.parquet"):
        pq = PROCESSED_DATA_DIR / name
        if pq.exists():
            df = pd.read_parquet(pq)
            if len(df) > max_rows:
                df = df.sample(n=max_rows, random_state=42)
            return df

    if not IEEE_TRAIN_TRANSACTION.exists():
        return None

    tx_cols = ["TransactionID", "isFraud"] + [
        c for c in FRAUD_RAW_INPUT_COLS if c not in {"DeviceType", "id_01"}
    ]
    tx = pd.read_csv(IEEE_TRAIN_TRANSACTION, usecols=tx_cols, nrows=max_rows, low_memory=False)
    if IEEE_TRAIN_IDENTITY.exists():
        ident = pd.read_csv(
            IEEE_TRAIN_IDENTITY,
            usecols=["TransactionID", "DeviceType", "id_01"],
            low_memory=False,
        )
        raw = tx.merge(ident, on="TransactionID", how="left")
    else:
        raw = tx
    return engineer_fraud_features(raw)


@st.cache_data(show_spinner=False)
def load_credit_analytics_df() -> pd.DataFrame | None:
    """Load UCI Default of Credit Card Clients locally if available."""
    if UCI_CREDIT_CSV.exists():
        df = pd.read_csv(UCI_CREDIT_CSV)
    elif UCI_CREDIT_XLS.exists():
        df = pd.read_excel(UCI_CREDIT_XLS, header=1)
    else:
        return None
    df.columns = [str(c).strip() for c in df.columns]
    if "PAY_1" in df.columns and "PAY_0" not in df.columns:
        df = df.rename(columns={"PAY_1": "PAY_0"})
    return df


@st.cache_resource(show_spinner=False)
def load_fraud_artifacts(model_name: str):
    fraud_dir = MODELS_DIR / "fraud"
    agg = joblib.load(fraud_dir / "fraud_aggregator.joblib")
    model = joblib.load(fraud_dir / f"fraud_{model_name}.joblib")
    return agg, model


@st.cache_resource(show_spinner=False)
def load_credit_artifact(model_name: str, calibrated: bool = True):
    credit_dir = MODELS_DIR / "credit"
    cal_path = credit_dir / f"credit_{model_name}_calibrated.joblib"
    if calibrated and cal_path.exists():
        return joblib.load(cal_path), True
    return joblib.load(credit_dir / f"credit_{model_name}.joblib"), False


def get_fraud_metadata() -> dict[str, Any] | None:
    return load_json(MODELS_DIR / "fraud" / "fraud_metadata.json")


def get_credit_metadata() -> dict[str, Any] | None:
    return load_json(MODELS_DIR / "credit" / "credit_metadata.json")


def get_fraud_comparison() -> pd.DataFrame | None:
    return load_csv_if_exists(str(REPORTS_DIR / "fraud_model_comparison.csv"))


def get_credit_comparison() -> pd.DataFrame | None:
    return load_csv_if_exists(str(REPORTS_DIR / "credit_model_comparison.csv"))


def get_credit_fairness() -> pd.DataFrame | None:
    return load_csv_if_exists(str(REPORTS_DIR / "credit_fairness_audit.csv"))
