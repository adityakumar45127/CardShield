"""Phase 4: Prediction-time feature engineering for Fraud & Credit Risk pipelines.

Both pipelines strictly use information available AT PREDICTION TIME:
  - Fraud: NO future look-ahead (`LEAD`), NO post-auth chargeback fields,
    and stateful encoders (`FraudTrainFittedAggregator`) fit ONLY on X_train.
  - Credit: Derived strictly from Apr-Sep 2005 statements to predict next-month
    default. Sensitive attribute `SEX` is excluded from the default modeling
    schema and retained separately for exploratory fairness diagnostics.

These canonical feature lists also serve as the exact contract between model
training (Phases 5-6) and Streamlit dashboard inference (Phase 8).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# ---------------------------------------------------------------------------
# Canonical Schema Contracts (used by modeling + dashboard inference)
# ---------------------------------------------------------------------------
FRAUD_RAW_INPUT_COLS: list[str] = [
    "TransactionAmt",
    "TransactionDT",
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "dist1",
    "P_emaildomain",
    "R_emaildomain",
    "C1",
    "C2",
    "C13",
    "C14",
    "D1",
    "D15",
    "M4",
    "M6",
    "DeviceType",
    "id_01",
]

FRAUD_NUMERIC_FEATURES: list[str] = [
    "TransactionAmt",
    "tx_amt_log1p",
    "tx_amt_decimal",
    "tx_amt_is_whole",
    "tx_hour",
    "tx_hour_sin",
    "tx_hour_cos",
    "tx_day_of_week_rel",
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2",
    "dist1",
    "C1",
    "C2",
    "C13",
    "C14",
    "c1_to_c14_ratio",
    "D1",
    "D15",
    "id_01",
    "has_identity_record",
    "p_email_missing",
    "r_email_missing",
    "dist1_missing",
    "addr1_missing",
    "card2_missing",
    "d1_missing",
    "d15_missing",
    "total_missing_core_count",
]

FRAUD_CATEGORICAL_FEATURES: list[str] = [
    "ProductCD",
    "card4",
    "card6",
    "DeviceType",
    "M4",
    "M6",
    "p_email_provider",
    "email_match_status",
    "product_x_card4",
    "product_x_device",
]

FRAUD_AGG_FEATURES: list[str] = [
    "tx_amt_zscore_by_product",
    "card1_train_freq",
    "p_email_train_freq",
]

CREDIT_RAW_REQUIRED_COLS: list[str] = [
    "LIMIT_BAL",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]

CREDIT_NUMERIC_FEATURES: list[str] = [
    "LIMIT_BAL",
    "log_limit_bal",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "latest_delay_months",
    "max_delay_6m",
    "months_delayed_1plus",
    "months_delayed_2plus",
    "pay_trend_sep_vs_apr",
    "pay_trend_sep_vs_aug",
    "any_revolving_zero_flag",
    "any_no_use_neg2_flag",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "util_ratio_latest",
    "util_ratio_mean_6m",
    "util_ratio_max_6m",
    "over_limit_flag",
    "bill_growth_sep_vs_apr",
    "bill_growth_ratio",
    "zero_or_neg_bill_count",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
    "total_bill_6m",
    "total_pay_6m",
    "mean_pay_amt_6m",
    "std_pay_amt_6m",
    "pay_to_prev_bill_latest",
    "pay_to_bill_ratio_6m",
    "zero_payment_months",
    "education_undocumented_flag",
    "marriage_undocumented_flag",
]

# SEX excluded by default from predictive model; retained for Phase 7 fairness audit.
CREDIT_CATEGORICAL_FEATURES: list[str] = [
    "education_clean",
    "marriage_clean",
]


def _extract_email_provider(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").str.strip().str.lower()
    provider = cleaned.str.split(".").str[0]
    return provider.fillna("MISSING").astype(str)


def _email_match_category(p_series: pd.Series, r_series: pd.Series) -> pd.Series:
    p = p_series.astype("string").str.strip().str.lower()
    r = r_series.astype("string").str.strip().str.lower()
    conds = [
        (p.isna() & r.isna()).to_numpy(dtype=bool),
        (p.notna() & r.isna()).to_numpy(dtype=bool),
        (p.isna() & r.notna()).to_numpy(dtype=bool),
        (p == r).fillna(False).to_numpy(dtype=bool),
    ]
    choices = ["both_missing", "purchaser_only", "recipient_only", "match"]
    return pd.Series(np.select(conds, choices, default="mismatch"), index=p_series.index)


def engineer_fraud_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create stateless, prediction-time fraud detection features.

    Missing optional raw columns are safely created as NaN so inference works
    consistently with partial records.
    """
    out = df.copy()
    for col in FRAUD_RAW_INPUT_COLS:
        if col not in out.columns:
            out[col] = np.nan

    amt = pd.to_numeric(out["TransactionAmt"], errors="coerce").clip(lower=0.0)
    dt = pd.to_numeric(out["TransactionDT"], errors="coerce").fillna(0.0)

    out["TransactionAmt"] = amt
    out["tx_amt_log1p"] = np.log1p(amt)
    out["tx_amt_decimal"] = (amt - np.floor(amt)).round(4)
    out["tx_amt_is_whole"] = (out["tx_amt_decimal"] == 0).astype("int8")

    tx_hour = ((dt % 86400) // 3600).astype("float32")
    out["tx_hour"] = tx_hour
    out["tx_hour_sin"] = np.sin(2.0 * np.pi * tx_hour / 24.0)
    out["tx_hour_cos"] = np.cos(2.0 * np.pi * tx_hour / 24.0)
    out["tx_day_of_week_rel"] = ((dt // 86400) % 7).astype("float32")

    # Numeric coercion for core indicators
    for num_col in ["card1", "card2", "card3", "card5", "addr1", "addr2", "dist1", "C1", "C2", "C13", "C14", "D1", "D15", "id_01"]:
        out[num_col] = pd.to_numeric(out[num_col], errors="coerce")

    out["c1_to_c14_ratio"] = np.where(
        out["C14"].fillna(0) > 0, out["C1"].fillna(0) / out["C14"], np.nan
    )

    # Explicit missingness indicators (informative missingness)
    out["has_identity_record"] = (
        out["DeviceType"].notna() | out["id_01"].notna()
    ).astype("int8")
    out["p_email_missing"] = out["P_emaildomain"].isna().astype("int8")
    out["r_email_missing"] = out["R_emaildomain"].isna().astype("int8")
    out["dist1_missing"] = out["dist1"].isna().astype("int8")
    out["addr1_missing"] = out["addr1"].isna().astype("int8")
    out["card2_missing"] = out["card2"].isna().astype("int8")
    out["d1_missing"] = out["D1"].isna().astype("int8")
    out["d15_missing"] = out["D15"].isna().astype("int8")

    core_miss_cols = ["card2", "addr1", "dist1", "P_emaildomain", "R_emaildomain", "D1", "D15", "DeviceType", "M4", "M6"]
    out["total_missing_core_count"] = out[core_miss_cols].isna().sum(axis=1).astype("int16")

    # Clean categoricals & interactions
    for cat_col in ["ProductCD", "card4", "card6", "DeviceType", "M4", "M6"]:
        out[cat_col] = out[cat_col].astype("string").str.strip().fillna("MISSING").astype(str)

    out["p_email_provider"] = _extract_email_provider(out["P_emaildomain"])
    out["email_match_status"] = _email_match_category(out["P_emaildomain"], out["R_emaildomain"])
    out["product_x_card4"] = out["ProductCD"] + "__" + out["card4"]
    out["product_x_device"] = out["ProductCD"] + "__" + out["DeviceType"]

    return out


class FraudTrainFittedAggregator(BaseEstimator, TransformerMixin):
    """Train-only frequency and per-product amount z-score encoder.

    Strictly fits statistics on X_train to prevent distribution leakage into
    validation/test splits.
    """

    def __init__(self) -> None:
        self.product_stats_: dict[str, tuple[float, float]] = {}
        self.global_amt_mean_: float = 0.0
        self.global_amt_std_: float = 1.0
        self.card1_freq_: dict[float, float] = {}
        self.p_email_freq_: dict[str, float] = {}

    def fit(self, X: pd.DataFrame, y=None) -> "FraudTrainFittedAggregator":
        amt = pd.to_numeric(X["TransactionAmt"], errors="coerce")
        self.global_amt_mean_ = float(amt.mean()) if amt.notna().any() else 0.0
        raw_std = float(amt.std(ddof=1)) if amt.count() > 1 else 1.0
        self.global_amt_std_ = raw_std if raw_std > 0 else 1.0

        self.product_stats_ = {}
        if "ProductCD" in X.columns:
            prod = X["ProductCD"].astype("string").fillna("MISSING")
            grp = pd.DataFrame({"prod": prod, "amt": amt}).groupby("prod")["amt"]
            for key, series in grp:
                mean_v = float(series.mean()) if series.notna().any() else self.global_amt_mean_
                std_v = float(series.std(ddof=1)) if series.count() > 1 else self.global_amt_std_
                self.product_stats_[str(key)] = (mean_v, std_v if std_v > 0 else self.global_amt_std_)

        if "card1" in X.columns:
            c1 = pd.to_numeric(X["card1"], errors="coerce")
            self.card1_freq_ = c1.value_counts(normalize=True, dropna=True).to_dict()
        else:
            self.card1_freq_ = {}

        if "P_emaildomain" in X.columns:
            pe = X["P_emaildomain"].astype("string").str.strip().str.lower().fillna("MISSING")
            self.p_email_freq_ = pe.value_counts(normalize=True).to_dict()
        else:
            self.p_email_freq_ = {}

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        amt = pd.to_numeric(out["TransactionAmt"], errors="coerce")
        prod = (
            out["ProductCD"].astype("string").fillna("MISSING").astype(str)
            if "ProductCD" in out.columns
            else pd.Series("MISSING", index=out.index)
        )
        means = prod.map(lambda p: self.product_stats_.get(p, (self.global_amt_mean_, self.global_amt_std_))[0])
        stds = prod.map(lambda p: self.product_stats_.get(p, (self.global_amt_mean_, self.global_amt_std_))[1])
        out["tx_amt_zscore_by_product"] = ((amt - means) / stds).astype("float32")

        if "card1" in out.columns:
            c1 = pd.to_numeric(out["card1"], errors="coerce")
            out["card1_train_freq"] = c1.map(self.card1_freq_).fillna(0.0).astype("float32")
        else:
            out["card1_train_freq"] = 0.0

        if "P_emaildomain" in out.columns:
            pe = out["P_emaildomain"].astype("string").str.strip().str.lower().fillna("MISSING")
            out["p_email_train_freq"] = pe.map(self.p_email_freq_).fillna(0.0).astype("float32")
        else:
            out["p_email_train_freq"] = 0.0

        return out


def engineer_credit_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free credit default risk features from 6-month repayment history."""
    out = df.copy()
    if "PAY_1" in out.columns and "PAY_0" not in out.columns:
        out = out.rename(columns={"PAY_1": "PAY_0"})

    missing = [c for c in CREDIT_RAW_REQUIRED_COLS if c not in out.columns]
    if missing:
        raise ValueError(f"Missing required credit feature columns: {missing}")

    pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]
    amt_cols = [f"PAY_AMT{i}" for i in range(1, 7)]

    for col in ["LIMIT_BAL", "AGE", "EDUCATION", "MARRIAGE"] + pay_cols + bill_cols + amt_cols:
        out[col] = pd.to_numeric(out[col], errors="raise")

    # Documented vs. undocumented demographic code handling
    out["education_undocumented_flag"] = (~out["EDUCATION"].isin([1, 2, 3, 4])).astype("int8")
    out["education_clean"] = out["EDUCATION"].where(out["EDUCATION"].isin([1, 2, 3, 4]), 4).astype(int).astype(str)
    out["marriage_undocumented_flag"] = (~out["MARRIAGE"].isin([1, 2, 3])).astype("int8")
    out["marriage_clean"] = out["MARRIAGE"].where(out["MARRIAGE"].isin([1, 2, 3]), 3).astype(int).astype(str)

    # Repayment delinquency summary (Apr-Sep 2005)
    pay_mat = out[pay_cols].to_numpy(dtype=float)
    out["latest_delay_months"] = np.maximum(0.0, out["PAY_0"])
    out["max_delay_6m"] = np.maximum(0.0, pay_mat.max(axis=1))
    out["months_delayed_1plus"] = (pay_mat >= 1).sum(axis=1).astype("int8")
    out["months_delayed_2plus"] = (pay_mat >= 2).sum(axis=1).astype("int8")
    out["pay_trend_sep_vs_apr"] = out["PAY_0"] - out["PAY_6"]
    out["pay_trend_sep_vs_aug"] = out["PAY_0"] - out["PAY_2"]
    out["any_revolving_zero_flag"] = (pay_mat == 0).any(axis=1).astype("int8")
    out["any_no_use_neg2_flag"] = (pay_mat == -2).any(axis=1).astype("int8")

    # Credit utilization & balance dynamics
    limits = out["LIMIT_BAL"].to_numpy(dtype=float)
    bill_mat = out[bill_cols].to_numpy(dtype=float)
    util_mat = np.divide(
        bill_mat,
        limits[:, None],
        out=np.zeros_like(bill_mat, dtype=float),
        where=limits[:, None] > 0,
    )

    out["log_limit_bal"] = np.log1p(out["LIMIT_BAL"].clip(lower=0.0))
    out["util_ratio_latest"] = util_mat[:, 0]
    out["util_ratio_mean_6m"] = util_mat.mean(axis=1)
    out["util_ratio_max_6m"] = util_mat.max(axis=1)
    out["over_limit_flag"] = (out["BILL_AMT1"] > out["LIMIT_BAL"]).astype("int8")
    out["bill_growth_sep_vs_apr"] = out["BILL_AMT1"] - out["BILL_AMT6"]
    out["bill_growth_ratio"] = np.where(
        out["LIMIT_BAL"] > 0, (out["BILL_AMT1"] - out["BILL_AMT6"]) / out["LIMIT_BAL"], 0.0
    )
    out["zero_or_neg_bill_count"] = (bill_mat <= 0).sum(axis=1).astype("int8")

    # Payment coverage dynamics
    amt_mat = out[amt_cols].to_numpy(dtype=float)
    out["total_bill_6m"] = bill_mat.sum(axis=1)
    out["total_pay_6m"] = amt_mat.sum(axis=1)
    out["mean_pay_amt_6m"] = amt_mat.mean(axis=1)
    out["std_pay_amt_6m"] = amt_mat.std(axis=1, ddof=1)
    out["pay_to_prev_bill_latest"] = np.where(
        out["BILL_AMT2"] > 0,
        np.clip(out["PAY_AMT1"] / out["BILL_AMT2"], 0.0, 5.0),
        0.0,
    )
    out["pay_to_bill_ratio_6m"] = np.where(
        out["total_bill_6m"] > 0,
        np.clip(out["total_pay_6m"] / out["total_bill_6m"], 0.0, 5.0),
        0.0,
    )
    out["zero_payment_months"] = (amt_mat == 0).sum(axis=1).astype("int8")

    return out
