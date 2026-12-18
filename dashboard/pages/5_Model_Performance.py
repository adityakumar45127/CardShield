"""CardShield — Page 6: Model Performance, Confusion Matrices & Calibration."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.data_loader import (
    get_credit_comparison,
    get_credit_metadata,
    get_fraud_comparison,
    get_fraud_metadata,
)

st.set_page_config(page_title="Model Performance — CardShield", page_icon="🧪", layout="wide")
st.title("🧪 Model Evaluation & Comparison")
st.caption("Fraud Detection and Credit Default Risk are evaluated **separately** — never pooled into one score.")


def _plot_cm(m: dict, title: str) -> go.Figure:
    z = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted 0", "Predicted 1"],
            y=["Actual 0", "Actual 1"],
            text=[[f"TN: {m['tn']:,}", f"FP: {m['fp']:,}"], [f"FN: {m['fn']:,}", f"TP: {m['tp']:,}"]],
            texttemplate="%{text}",
            colorscale="Blues",
        )
    )
    fig.update_layout(title=title, height=340)
    return fig


tab_fraud, tab_credit = st.tabs(["Fraud Detection (IEEE-CIS)", "Credit Default Risk (UCI 350)"])

with tab_fraud:
    f_comp = get_fraud_comparison()
    f_meta = get_fraud_metadata()
    if f_comp is None or f_meta is None:
        st.warning("Fraud model artifacts missing. Run `python -m src.fraud_model` first.")
    else:
        st.caption(
            f"Test prevalence PR-AUC random baseline: **{f_meta['test_prevalence_pr_auc_baseline']:.4f}** | "
            f"Best model (by validation PR-AUC): **{f_meta['best_model_by_val_pr_auc']}**"
        )
        show_cols = [c for c in ["model", "paradigm", "val_pr_auc", "pr_auc", "roc_auc", "precision", "recall", "f1", "fpr", "fnr", "tuned_threshold_f1", "accuracy_ref_only"] if c in f_comp.columns]
        st.dataframe(f_comp[show_cols], use_container_width=True)

        melted = f_comp.melt(id_vars=["model"], value_vars=["pr_auc", "roc_auc", "precision", "recall", "f1"], var_name="metric", value_name="score")
        st.plotly_chart(
            px.bar(melted, x="model", y="score", color="metric", barmode="group", title="Fraud Models — Key Metrics (Chronological Test Set)"),
            use_container_width=True,
        )

        sel_f = st.selectbox("Inspect Fraud Confusion Matrix & Threshold Trade-Off", list(f_meta["models"].keys()))
        m_f = f_meta["models"][sel_f]["test_metrics_f1_threshold"]
        col1, col2 = st.columns(2)
        col1.plotly_chart(_plot_cm(m_f, f"{sel_f} @ F1 Threshold ({m_f['threshold']:.3f})"), use_container_width=True)
        if "test_metrics_fpr5_threshold" in f_meta["models"][sel_f]:
            m_fpr5 = f_meta["models"][sel_f]["test_metrics_fpr5_threshold"]
            col2.plotly_chart(_plot_cm(m_fpr5, f"{sel_f} @ Max Recall (FPR<=5%, thr={m_fpr5['threshold']:.3f})"), use_container_width=True)

with tab_credit:
    c_comp = get_credit_comparison()
    c_meta = get_credit_metadata()
    if c_comp is None or c_meta is None:
        st.warning("Credit model artifacts missing. Run `python -m src.credit_risk_model` first.")
    else:
        st.caption(
            f"Best model (by validation PR-AUC): **{c_meta['best_model_by_val_pr_auc']}** | "
            f"Calibrated Brier: **{c_meta['best_model_calibrated_test_summary']['brier_score']:.4f}** | "
            f"ECE: **{c_meta['best_model_calibrated_test_summary']['ece']:.4f}**"
        )
        show_cols = [c for c in ["model", "val_pr_auc", "pr_auc", "roc_auc", "precision", "recall", "f1", "fpr", "fnr", "brier_score", "ece", "tuned_threshold_f1"] if c in c_comp.columns]
        st.dataframe(c_comp[show_cols], use_container_width=True)

        sel_c = st.selectbox("Inspect Credit Confusion Matrix & Calibration", list(c_meta["models"].keys()))
        m_c = c_meta["models"][sel_c]["test_metrics"]
        bins = c_meta["models"][sel_c]["test_calibration"]["bins"]
        col1, col2 = st.columns(2)
        col1.plotly_chart(_plot_cm(m_c, f"{sel_c} @ F1 Threshold ({m_c['threshold']:.3f})"), use_container_width=True)
        if bins:
            b_df = pd.DataFrame(bins)
            fig_cal = go.Figure()
            fig_cal.add_trace(go.Scatter(x=b_df["mean_predicted_prob"], y=b_df["observed_positive_rate"], mode="lines+markers", name=sel_c))
            fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Perfect Calibration"))
            fig_cal.update_layout(title=f"Reliability Diagram — {sel_c} (Uncalibrated)", xaxis_title="Mean Predicted Prob", yaxis_title="Observed Default Rate", height=340)
            col2.plotly_chart(fig_cal, use_container_width=True)
        st.info(c_meta["responsible_ai_disclaimer"])
