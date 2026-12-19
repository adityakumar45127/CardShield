"""CardShield — Page 3: Interactive Fraud Prediction & SHAP Explanation."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.data_loader import get_fraud_metadata, load_fraud_artifacts
from src.explainability import explain_single_prediction
from src.feature_engineering import engineer_fraud_features
from src.fraud_model import FRAUD_ALL_MODEL_COLS, assign_fraud_risk_tier

st.set_page_config(page_title="Fraud Prediction — CardShield", page_icon="🚨", layout="wide")
st.title("🚨 Real-Time Fraud Scoring & SHAP Explanation")

meta = get_fraud_metadata()
if meta is None:
    st.warning("No trained fraud model found. Run `python -m src.fraud_model` first.")
    st.stop()

model_names = list(meta["models"].keys())
default_idx = model_names.index(meta["best_model_by_val_pr_auc"]) if meta["best_model_by_val_pr_auc"] in model_names else 0
selected_model = st.sidebar.selectbox("Select Trained Fraud Model", model_names, index=default_idx)
threshold = float(meta["models"][selected_model]["tuned_threshold_f1"])
st.sidebar.metric("Validation-Tuned Threshold", f"{threshold:.3f}")

with st.form("fraud_input_form"):
    st.subheader("Enter Transaction Attributes (IEEE-CIS Exact Schema)")
    c1, c2, c3, c4 = st.columns(4)
    tx_amt = c1.number_input("TransactionAmt (USD)", min_value=0.01, max_value=50000.0, value=149.99, step=10.0)
    tx_dt = c2.number_input("TransactionDT (rel. seconds)", min_value=0, max_value=20_000_000, value=86400 + 3600 * 14)
    product_cd = c3.selectbox("ProductCD", ["W", "C", "R", "H", "S"])
    device_type = c4.selectbox("DeviceType", ["MISSING", "desktop", "mobile"])

    d1, d2, d3, d4 = st.columns(4)
    card1 = d1.number_input("card1 (masked issuer)", min_value=1000, max_value=20000, value=9500)
    card4 = d2.selectbox("card4 (network)", ["visa", "mastercard", "discover", "american express", "MISSING"])
    card6 = d3.selectbox("card6 (funding type)", ["debit", "credit", "MISSING"])
    id_01_present = d4.checkbox("Identity score id_01 present?", value=False)
    id_01 = d4.number_input("id_01", min_value=-100.0, max_value=0.0, value=-5.0, disabled=not id_01_present)

    e1, e2, e3, e4 = st.columns(4)
    p_email = e1.text_input("P_emaildomain (blank = missing)", value="gmail.com")
    r_email = e2.text_input("R_emaildomain (blank = missing)", value="")
    m4 = e3.selectbox("M4 match flag", ["MISSING", "M0", "M1", "M2"])
    m6 = e4.selectbox("M6 match flag", ["MISSING", "T", "F"])

    f1, f2, f3, f4 = st.columns(4)
    c1_val = f1.number_input("C1 (count feature)", min_value=0.0, value=1.0)
    c14_val = f2.number_input("C14 (count feature)", min_value=0.0, value=1.0)
    d1_val = f3.number_input("D1 (days delta)", min_value=0.0, value=0.0)
    dist1_val = f4.number_input("dist1 (0 = missing)", min_value=0.0, value=0.0)

    submitted = st.form_submit_button("Score Transaction", type="primary")

if submitted:
    row = pd.DataFrame(
        [
            {
                "TransactionAmt": tx_amt,
                "TransactionDT": tx_dt,
                "ProductCD": product_cd,
                "card1": card1,
                "card2": None,
                "card3": 150.0,
                "card4": None if card4 == "MISSING" else card4,
                "card5": None,
                "card6": None if card6 == "MISSING" else card6,
                "addr1": None,
                "addr2": 87.0,
                "dist1": None if dist1_val == 0.0 else dist1_val,
                "P_emaildomain": p_email.strip() or None,
                "R_emaildomain": r_email.strip() or None,
                "C1": c1_val,
                "C2": c1_val,
                "C13": 1.0,
                "C14": c14_val,
                "D1": d1_val,
                "D15": d1_val,
                "M4": None if m4 == "MISSING" else m4,
                "M6": None if m6 == "MISSING" else m6,
                "DeviceType": None if device_type == "MISSING" else device_type,
                "id_01": id_01 if id_01_present else None,
            }
        ]
    )

    agg, model = load_fraud_artifacts(selected_model)
    fe = agg.transform(engineer_fraud_features(row))

    n_v_feats = meta["models"].get(selected_model, {}).get("n_v_features", 0)
    if selected_model == meta.get("best_model_by_val_pr_auc") and n_v_feats > 0:
        model_cols = list(meta["numeric_features"]) + list(meta["categorical_features"])
        st.caption(
            f"Note: `{selected_model}` uses {n_v_feats} train-selected anonymized `V*` features; "
            "omitted `V*` fields default to missing (`NaN`) using XGBoost's native missing-value routing."
        )
    else:
        model_cols = list(FRAUD_ALL_MODEL_COLS)
    for col in model_cols:
        if col not in fe.columns:
            fe[col] = float("nan")
    X = fe[model_cols]

    if selected_model == "isolation_forest":
        prob = float(model["scorer"].score_samples_normalized(model["preprocessor"].transform(X))[0])
    else:
        prob = float(model.predict_proba(X)[0, 1])

    pred = int(prob >= threshold)
    tier = assign_fraud_risk_tier(prob, threshold)

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Fraud Score / Prob", f"{prob*100:.2f}%")
    m2.metric("Decision @ Threshold", "FLAGGED SUSPICIOUS" if pred == 1 else "NOT FLAGGED")
    m3.metric("Risk Category", tier)

    if selected_model != "isolation_forest":
        exp = explain_single_prediction(
            model, X, top_k=10, predicted_probability=prob, target_label="fraud"
        )
        st.info(exp["explanation_text"])
        contrib = exp["contributions"].sort_values("shap_value")
        fig = px.bar(
            contrib, x="shap_value", y="feature", color="direction", orientation="h",
            title="Local SHAP Feature Contributions (Top 10)",
            color_discrete_map={"Increases Risk Score": "#C73E1D", "Decreases Risk Score": "#2E86AB"},
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Isolation Forest outputs an unsupervised anomaly score (normalized to [0, 1]); select a supervised model for SHAP attributions.")
