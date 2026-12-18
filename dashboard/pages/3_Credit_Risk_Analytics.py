"""CardShield — Page 4: Credit Risk Analytics (UCI Dataset 350)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.data_loader import get_credit_fairness, load_credit_analytics_df

st.set_page_config(page_title="Credit Risk Analytics — CardShield", page_icon="🏦", layout="wide")
st.title("🏦 Credit Default Risk Analytics (UCI Dataset 350)")
st.caption("Account-level credit repayment risk — strictly independent from IEEE-CIS fraud analytics.")

df = load_credit_analytics_df()
if df is None:
    st.warning("UCI dataset not found. Run `python -m src.credit_risk_model --fetch-uci` or add files per `data/README.md`.")
    st.stop()

target_col = next(c for c in df.columns if "default" in c.lower())
default_rate = float(df[target_col].mean() * 100)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Accounts", f"{len(df):,}")
c2.metric("Defaulted Next Month", f"{int(df[target_col].sum()):,}")
c3.metric("Portfolio Default Rate", f"{default_rate:.2f}%")
c4.metric("Median Credit Limit", f"NT$ {df['LIMIT_BAL'].median():,.0f}")

col_l, col_r = st.columns(2)
with col_l:
    pay0 = df.groupby("PAY_0", as_index=False)[target_col].agg(["count", "mean"]).reset_index()
    pay0["default_rate_pct"] = pay0["mean"] * 100
    fig_pay = px.bar(
        pay0, x="PAY_0", y="default_rate_pct", color="count",
        title="Default Rate (%) by Latest Repayment Status (PAY_0)",
        labels={"PAY_0": "PAY_0 (-2, 0 = undocumented; -1 = duly; 1+ = delayed months)", "default_rate_pct": "Default Rate (%)"},
    )
    st.plotly_chart(fig_pay, use_container_width=True)

with col_r:
    df["limit_quintile"] = pd.qcut(df["LIMIT_BAL"], 5, labels=["Q1 (Low)", "Q2", "Q3", "Q4", "Q5 (High)"])
    q_stats = df.groupby("limit_quintile", observed=False, as_index=False)[target_col].mean()
    q_stats["default_rate_pct"] = q_stats[target_col] * 100
    fig_lim = px.bar(
        q_stats, x="limit_quintile", y="default_rate_pct",
        title="Default Rate (%) by Credit Limit Quintile",
        labels={"limit_quintile": "Credit Limit Quintile", "default_rate_pct": "Default Rate (%)"},
        color_discrete_sequence=["#D97706"],
    )
    st.plotly_chart(fig_lim, use_container_width=True)

# Utilization band chart
df["util_ratio"] = np.where(df["LIMIT_BAL"] > 0, df["BILL_AMT1"] / df["LIMIT_BAL"], 0.0)
df["util_band"] = pd.cut(
    df["util_ratio"],
    bins=[-np.inf, 0, 0.3, 0.6, 0.9, 1.0, np.inf],
    labels=["<= 0%", "0-30%", "30-60%", "60-90%", "90-100%", "> 100%"],
)
u_stats = df.groupby("util_band", observed=False, as_index=False)[target_col].agg(["count", "mean"]).reset_index()
u_stats["default_rate_pct"] = u_stats["mean"] * 100
fig_util = px.bar(
    u_stats, x="util_band", y="default_rate_pct", color="count",
    title="Default Rate (%) by Latest Bill-to-Limit Utilization Band",
    labels={"util_band": "Utilization Band", "default_rate_pct": "Default Rate (%)"},
)
st.plotly_chart(fig_util, use_container_width=True)

# Exploratory fairness audit table
fair_df = get_credit_fairness()
if fair_df is not None:
    st.subheader("Exploratory Subgroup Fairness Audit (Test Set — Not Proof of Fairness)")
    st.dataframe(fair_df, use_container_width=True)
