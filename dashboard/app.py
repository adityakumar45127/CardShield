"""CardShield — Page 1: Executive Overview (Streamlit Multipage Entry Point).

Run from repository root:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.data_loader import (
    get_credit_metadata,
    get_fraud_metadata,
    load_credit_analytics_df,
    load_fraud_analytics_sample,
)

st.set_page_config(
    page_title="CardShield — Executive Overview",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ CardShield — Credit Card Fraud & Risk Analytics Platform")
st.caption(
    "Dual-pipeline financial analytics demonstrating transaction-level fraud detection "
    "(IEEE-CIS) and account-level credit default prediction (UCI 350) as **strictly separate** experiments."
)

st.info(
    "**Important Distinction:** Historical labeled outcomes (`isFraud` / `default`) come from "
    "ground-truth public benchmark labels. Model-predicted suspicious counts reflect **validation-tuned "
    "test-set alerts**, never guaranteed real-world fraud prevention or lending readiness."
)

fraud_meta = get_fraud_metadata()
credit_meta = get_credit_metadata()
fraud_df = load_fraud_analytics_sample()
credit_df = load_credit_analytics_df()

# ---------------------------------------------------------------------------
# Track A: Fraud Detection Highlights
# ---------------------------------------------------------------------------
st.subheader("1. Transaction Fraud Detection Pipeline (IEEE-CIS)")
c1, c2, c3, c4 = st.columns(4)

if fraud_meta:
    best_f = fraud_meta["best_model_by_val_pr_auc"]
    m_f = fraud_meta["models"][best_f]["test_metrics_f1_threshold"]
    total_analyzed = sum(fraud_meta["split_sizes"].values())
    predicted_alerts = m_f["tp"] + m_f["fp"]
    actual_fraud_test = m_f["tp"] + m_f["fn"]

    c1.metric("Labeled Transactions (All Splits)", f"{total_analyzed:,}")
    c2.metric("Actual Test Fraud Rate", f"{m_f['positive_rate_actual']*100:.2f}%", f"{actual_fraud_test:,} actual cases")
    c3.metric("Predicted Suspicious Alerts (Test)", f"{predicted_alerts:,}", f"TPR/Recall: {m_f['recall']*100:.1f}%")
    c4.metric(f"Best Test PR-AUC ({best_f})", f"{m_f['pr_auc']:.4f}", f"ROC-AUC: {m_f['roc_auc']:.4f}")
elif fraud_df is not None:
    c1.metric("Loaded Sample Rows", f"{len(fraud_df):,}")
    c2.metric("Sample Historical Fraud Rate", f"{fraud_df['isFraud'].mean()*100:.2f}%")
    c3.metric("Predicted Alerts", "Pending Training")
    c4.metric("Best PR-AUC", "Pending Training")
    st.warning("Fraud models not trained yet. Run `python -m src.fraud_model` to populate model metrics.")
else:
    st.warning(
        "IEEE-CIS dataset and trained fraud models not found yet. "
        "Follow `data/README.md` to add raw CSVs, then run `python -m src.fraud_model`."
    )

st.divider()

# ---------------------------------------------------------------------------
# Track B: Credit Default Risk Highlights
# ---------------------------------------------------------------------------
st.subheader("2. Credit Default Risk Pipeline (UCI Dataset 350)")
k1, k2, k3, k4 = st.columns(4)

if credit_meta:
    best_c = credit_meta["best_model_by_val_pr_auc"]
    m_c = credit_meta["models"][best_c]["test_metrics"]
    total_clients = sum(credit_meta["split_sizes"].values())
    k1.metric("Total Analyzed Clients", f"{total_clients:,}")
    k2.metric("Actual Test Default Rate", f"{m_c['positive_rate_actual']*100:.2f}%")
    k3.metric(f"Best Test ROC-AUC ({best_c})", f"{m_c['roc_auc']:.4f}", f"PR-AUC: {m_c['pr_auc']:.4f}")
    k4.metric("Calibrated Test Brier / ECE", f"{credit_meta['best_model_calibrated_test_summary']['brier_score']:.4f}", f"ECE: {credit_meta['best_model_calibrated_test_summary']['ece']:.4f}")
elif credit_df is not None:
    target_c = next(c for c in credit_df.columns if "default" in c.lower())
    k1.metric("Total Clients", f"{len(credit_df):,}")
    k2.metric("Historical Default Rate", f"{credit_df[target_c].mean()*100:.2f}%")
    k3.metric("Best ROC-AUC", "Pending Training")
    k4.metric("Calibrated Brier", "Pending Training")
    st.warning("Credit models not trained yet. Run `python -m src.credit_risk_model` to populate metrics.")
else:
    st.warning(
        "UCI Credit dataset and models not found yet. "
        "Run `python -m src.credit_risk_model --fetch-uci` to download and train."
    )

st.divider()

# ---------------------------------------------------------------------------
# Navigation & Governance Summary
# ---------------------------------------------------------------------------
st.subheader("3. Key Architectural Principles & Navigation")
left, right = st.columns(2)
with left:
    st.markdown(
        """
- **Fraud Analytics** — Temporal trends, amount skew, high-risk segments, and gross exposure.
- **Fraud Prediction** — Interactive auth-time scoring + local SHAP explanation.
- **Model Performance** — Side-by-side comparison tables, confusion matrices, and calibration bins.
        """
    )
with right:
    st.markdown(
        """
- **Credit Risk Analytics** — Limit quintiles, `PAY_0` audit, utilization, and fairness slice.
- **Credit Risk Prediction** — Calibrated default scoring + SHAP drivers + limitations.
- **Strict Separation** — Zero joins between IEEE-CIS and UCI 350 anywhere in SQL, ML, or UI.
        """
    )
