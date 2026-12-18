"""CardShield — Page 2: Fraud Analytics (IEEE-CIS, Historical Labeled Data)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.data_loader import load_fraud_analytics_sample

st.set_page_config(page_title="Fraud Analytics — CardShield", page_icon="📊", layout="wide")
st.title("📊 Fraud Analytics (Historical Labeled IEEE-CIS Data)")

df = load_fraud_analytics_sample()
if df is None:
    st.warning("IEEE-CIS data not found. Place CSVs in `data/raw/ieee_cis/` (see `data/README.md`).")
    st.stop()

if "TransactionDT" in df.columns:
    df["tx_day"] = (df["TransactionDT"] // 86400).astype(int)
    df["tx_hour"] = ((df["TransactionDT"] % 86400) // 3600).astype(int)

# Sidebar filters
products = ["All"] + sorted(df["ProductCD"].fillna("MISSING").astype(str).unique().tolist())
sel_prod = st.sidebar.selectbox("Filter ProductCD", products)
if sel_prod != "All":
    df = df[df["ProductCD"].fillna("MISSING").astype(str) == sel_prod]

total_tx = len(df)
fraud_tx = int(df["isFraud"].sum())
fraud_amt = float(df.loc[df["isFraud"] == 1, "TransactionAmt"].sum())
total_amt = float(df["TransactionAmt"].sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Transactions Displayed", f"{total_tx:,}")
c2.metric("Historical Fraud Cases", f"{fraud_tx:,}")
c3.metric("Fraud Rate", f"{(fraud_tx / total_tx * 100) if total_tx else 0:.2f}%")
c4.metric("Gross Labeled Fraud Exposure", f"${fraud_amt:,.0f}")

st.caption(
    "**Exposure Assumption:** Gross labeled `TransactionAmt` USD of historical `isFraud == 1` rows "
    "in the loaded split/sample. Does **not** account for chargeback recovery, interchange fees, or realized bank savings."
)

# 1. Temporal trend
if "tx_day" in df.columns:
    daily = df.groupby("tx_day", as_index=False).agg(tx_count=("isFraud", "count"), fraud_rate=("isFraud", "mean"))
    daily["fraud_rate_pct"] = daily["fraud_rate"] * 100
    fig_day = px.line(
        daily, x="tx_day", y="fraud_rate_pct",
        title="Historical Fraud Rate (%) Over Relative Day (TransactionDT)",
        labels={"tx_day": "Relative Day (not calendar date)", "fraud_rate_pct": "Fraud Rate (%)"},
    )
    st.plotly_chart(fig_day, use_container_width=True)

col_l, col_r = st.columns(2)
# 2. Amount distribution (log1p)
with col_l:
    plot_df = df[["TransactionAmt", "isFraud"]].copy()
    plot_df["Class"] = plot_df["isFraud"].map({0: "Genuine", 1: "Fraud"})
    plot_df["log1p_amt"] = np.log1p(plot_df["TransactionAmt"].clip(lower=0))
    if len(plot_df) > 25_000:
        plot_df = plot_df.sample(n=25_000, random_state=42)
    fig_amt = px.histogram(
        plot_df, x="log1p_amt", color="Class", barmode="overlay", histnorm="probability density",
        nbins=50, opacity=0.55,
        title="log1p(TransactionAmt) Density by Class",
        color_discrete_map={"Genuine": "#2E86AB", "Fraud": "#C73E1D"},
    )
    st.plotly_chart(fig_amt, use_container_width=True)

# 3. High-risk segments
with col_r:
    seg_choice = st.selectbox("Segment Feature", ["ProductCD", "card4", "card6", "DeviceType", "email_match_status"])
    seg = df.assign(segment=df[seg_choice].fillna("MISSING").astype(str)).groupby("segment", as_index=False).agg(
        tx_count=("isFraud", "count"),
        fraud_rate=("isFraud", "mean"),
        fraud_usd=("TransactionAmt", lambda s: float(s[df.loc[s.index, "isFraud"] == 1].sum())),
    )
    seg = seg[seg["tx_count"] >= 50].sort_values("fraud_rate", ascending=False)
    seg["fraud_rate_pct"] = seg["fraud_rate"] * 100
    fig_seg = px.bar(
        seg, x="segment", y="fraud_rate_pct", color="fraud_usd",
        title=f"Fraud Rate (%) by {seg_choice} (n >= 50)",
        labels={"segment": seg_choice, "fraud_rate_pct": "Fraud Rate (%)", "fraud_usd": "Fraud USD"},
    )
    st.plotly_chart(fig_seg, use_container_width=True)
