"""CardShield — Page 5: Interactive Credit Default Risk Prediction."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.data_loader import get_credit_metadata, load_credit_artifact
from src.credit_risk_model import CREDIT_ALL_MODEL_COLS, assign_credit_risk_tier
from src.explainability import explain_single_prediction
from src.feature_engineering import engineer_credit_features

st.set_page_config(page_title="Credit Risk Prediction — CardShield", page_icon="📉", layout="wide")
st.title("📉 Credit Default Risk Scoring & SHAP Explanation")

meta = get_credit_metadata()
if meta is None:
    st.warning("No trained credit models found. Run `python -m src.credit_risk_model` first.")
    st.stop()

model_names = list(meta["models"].keys())
default_idx = model_names.index(meta["best_model_by_val_pr_auc"]) if meta["best_model_by_val_pr_auc"] in model_names else 0
selected_model = st.sidebar.selectbox("Select Credit Model", model_names, index=default_idx)
use_cal = st.sidebar.checkbox("Use Calibrated Probabilities (if available)", value=True)
threshold = float(meta["models"][selected_model]["tuned_threshold_f1"])
st.sidebar.metric("Validation-Tuned Threshold", f"{threshold:.3f}")

with st.form("credit_input_form"):
    st.subheader("Enter Account Attributes (Note: `SEX` excluded from prediction model)")
    c1, c2, c3, c4 = st.columns(4)
    limit_bal = c1.number_input("LIMIT_BAL (NT$)", min_value=1000, max_value=2_000_000, value=100000, step=10000)
    age = c2.number_input("AGE", min_value=18, max_value=100, value=32)
    education = c3.selectbox("EDUCATION (1=Grad, 2=Univ, 3=HS, 4=Other)", [1, 2, 3, 4])
    marriage = c4.selectbox("MARRIAGE (1=Married, 2=Single, 3=Other)", [1, 2, 3])

    st.markdown("**Repayment Status History (`-2`=no use, `-1`=paid duly, `0`=revolving, `1..8`=months delayed)**")
    pcols = st.columns(6)
    pay_0 = pcols[0].number_input("PAY_0 (Sep)", -2, 8, 0)
    pay_2 = pcols[1].number_input("PAY_2 (Aug)", -2, 8, 0)
    pay_3 = pcols[2].number_input("PAY_3 (Jul)", -2, 8, 0)
    pay_4 = pcols[3].number_input("PAY_4 (Jun)", -2, 8, 0)
    pay_5 = pcols[4].number_input("PAY_5 (May)", -2, 8, 0)
    pay_6 = pcols[5].number_input("PAY_6 (Apr)", -2, 8, 0)

    bcols = st.columns(2)
    latest_bill = bcols[0].number_input("Latest Bill Amount (BILL_AMT1, NT$)", -50000.0, 2_000_000.0, 40000.0, step=5000.0)
    latest_pay = bcols[1].number_input("Latest Payment Amount (PAY_AMT1, NT$)", 0.0, 1_000_000.0, 5000.0, step=1000.0)

    submitted = st.form_submit_button("Estimate Default Risk", type="primary")

if submitted:
    row = pd.DataFrame(
        [
            {
                "LIMIT_BAL": limit_bal,
                "AGE": age,
                "EDUCATION": education,
                "MARRIAGE": marriage,
                "PAY_0": pay_0,
                "PAY_2": pay_2,
                "PAY_3": pay_3,
                "PAY_4": pay_4,
                "PAY_5": pay_5,
                "PAY_6": pay_6,
                "BILL_AMT1": latest_bill,
                "BILL_AMT2": latest_bill,
                "BILL_AMT3": latest_bill,
                "BILL_AMT4": latest_bill,
                "BILL_AMT5": latest_bill,
                "BILL_AMT6": latest_bill,
                "PAY_AMT1": latest_pay,
                "PAY_AMT2": latest_pay,
                "PAY_AMT3": latest_pay,
                "PAY_AMT4": latest_pay,
                "PAY_AMT5": latest_pay,
                "PAY_AMT6": latest_pay,
            }
        ]
    )
    fe = engineer_credit_features(row)
    X = fe[CREDIT_ALL_MODEL_COLS]

    scoring_model, is_cal = load_credit_artifact(selected_model, calibrated=use_cal)
    prob = float(scoring_model.predict_proba(X)[0, 1])
    pred = int(prob >= threshold)
    band = assign_credit_risk_tier(prob, threshold)

    st.divider()
    k1, k2, k3 = st.columns(3)
    k1.metric("Predicted Default Probability", f"{prob*100:.2f}%", "Calibrated" if is_cal else "Uncalibrated")
    k2.metric("Predicted Class", "DEFAULT RISK" if pred == 1 else "NON-DEFAULT")
    k3.metric("Indicative Risk Band", band)

    # SHAP explanation on base pipeline for clean Tree/Linear attribution
    base_pipe, _ = load_credit_artifact(selected_model, calibrated=False)
    exp = explain_single_prediction(
        base_pipe, X, top_k=10, predicted_probability=prob, target_label="credit default"
    )
    st.info(exp["explanation_text"])
    contrib = exp["contributions"].sort_values("shap_value")
    fig = px.bar(
        contrib, x="shap_value", y="feature", color="direction", orientation="h",
        title="Local SHAP Feature Contributions (Base Pipeline, Top 10)",
        color_discrete_map={"Increases Risk Score": "#D97706", "Decreases Risk Score": "#2E86AB"},
    )
    st.plotly_chart(fig, use_container_width=True)

    st.warning(meta["responsible_ai_disclaimer"])
