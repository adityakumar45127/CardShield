"""Phase 4: Leak-free data splitting, downcasting, and preprocessing pipelines.

Key principles enforced:
  1. Fraud dataset (IEEE-CIS) MUST use a chronological split ordered by
     `TransactionDT` to prevent temporal data leakage.
  2. Credit dataset (UCI 350) uses a stratified random split with a fixed seed
     because it is a cross-sectional snapshot of 30,000 accounts.
  3. All imputers, scalers, encoders, and high-missingness filters MUST be
     fitted strictly on the training split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RANDOM_SEED, configure_logging

logger = configure_logging("cardshield.preprocessing")


def downcast_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast float64/int64 columns to reduce memory usage on student laptops."""
    out = df.copy()
    for col in out.select_dtypes(include=["float64"]).columns:
        out[col] = out[col].astype("float32")
    for col in out.select_dtypes(include=["int64"]).columns:
        col_min, col_max = out[col].min(), out[col].max()
        if col_min >= -128 and col_max <= 127:
            out[col] = out[col].astype("int8")
        elif col_min >= -32768 and col_max <= 32767:
            out[col] = out[col].astype("int16")
        elif col_min >= -2147483648 and col_max <= 2147483647:
            out[col] = out[col].astype("int32")
    return out


def assert_no_temporal_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    time_col: str = "TransactionDT",
    embargo_seconds: int = 0,
) -> None:
    """Raise ValueError if any validation or test row precedes training time."""
    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("Train, validation, and test splits must all be non-empty.")

    train_max = float(train_df[time_col].max())
    val_min = float(val_df[time_col].min())
    val_max = float(val_df[time_col].max())
    test_min = float(test_df[time_col].min())

    if val_min < train_max + embargo_seconds:
        raise ValueError(
            f"Temporal leakage detected between train and val: "
            f"train_max={train_max}, val_min={val_min}, embargo={embargo_seconds}"
        )
    if test_min < val_max + embargo_seconds:
        raise ValueError(
            f"Temporal leakage detected between val and test: "
            f"val_max={val_max}, test_min={test_min}, embargo={embargo_seconds}"
        )


def chronological_split(
    df: pd.DataFrame,
    time_col: str = "TransactionDT",
    tie_breaker_col: str | None = "TransactionID",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    embargo_seconds: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a time-ordered dataframe chronologically into train / val / test.

    If `embargo_seconds > 0`, rows within the embargo buffer immediately after
    train_end and val_end are excluded to reduce boundary autocorrelation.
    """
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be in (0, 1) and sum to < 1.")
    if time_col not in df.columns:
        raise ValueError(f"Missing time column '{time_col}' for chronological split.")

    sort_cols = [time_col]
    if tie_breaker_col and tie_breaker_col in df.columns:
        sort_cols.append(tie_breaker_col)
    ordered = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    n = len(ordered)
    train_end_idx = int(n * train_frac)
    val_end_idx = int(n * (train_frac + val_frac))

    train_df = ordered.iloc[:train_end_idx].copy()
    train_max_t = float(train_df[time_col].max())

    if embargo_seconds > 0:
        val_candidates = ordered.iloc[train_end_idx:val_end_idx]
        val_df = val_candidates[val_candidates[time_col] >= train_max_t + embargo_seconds].copy()
        val_max_t = float(val_df[time_col].max()) if not val_df.empty else train_max_t
        test_candidates = ordered.iloc[val_end_idx:]
        test_df = test_candidates[test_candidates[time_col] >= val_max_t + embargo_seconds].copy()
    else:
        val_df = ordered.iloc[train_end_idx:val_end_idx].copy()
        test_df = ordered.iloc[val_end_idx:].copy()

    assert_no_temporal_leakage(train_df, val_df, test_df, time_col=time_col, embargo_seconds=embargo_seconds)
    logger.info(
        "Chronological split complete: train=%d, val=%d, test=%d (embargo=%ds)",
        len(train_df),
        len(val_df),
        len(test_df),
        embargo_seconds,
    )
    return train_df, val_df, test_df


def stratified_split(
    df: pd.DataFrame,
    target_col: str,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform reproducible stratified train / val / test split for tabular datasets."""
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be in (0, 1) and sum to < 1.")

    temp_frac = round(1.0 - train_frac, 10)
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_frac,
        stratify=df[target_col],
        random_state=random_state,
    )
    val_share_of_temp = round(val_frac / temp_frac, 10)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=round(1.0 - val_share_of_temp, 10),
        stratify=temp_df[target_col],
        random_state=random_state,
    )
    logger.info(
        "Stratified split complete: train=%d, val=%d, test=%d",
        len(train_df),
        len(val_df),
        len(test_df),
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def identify_high_missing_cols(
    train_df: pd.DataFrame, max_missing_frac: float = 0.90
) -> list[str]:
    """Identify columns exceeding `max_missing_frac` using TRAINING data only."""
    missing_frac = train_df.isna().mean()
    return sorted(missing_frac[missing_frac > max_missing_frac].index.tolist())


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    scale_numeric: bool = True,
    sparse_output: bool = False,
) -> ColumnTransformer:
    """Build a leak-free scikit-learn ColumnTransformer for numeric and categorical features.

    Must be fitted strictly on the training split (e.g., inside a Pipeline).
    """
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(steps=num_steps)

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=sparse_output,
                    min_frequency=10,
                ),
            ),
        ]
    )

    transformers: list[tuple[str, object, list[str]]] = []
    if numeric_cols:
        transformers.append(("num", numeric_pipe, list(numeric_cols)))
    if categorical_cols:
        transformers.append(("cat", categorical_pipe, list(categorical_cols)))

    return ColumnTransformer(transformers=transformers, remainder="drop")
