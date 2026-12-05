"""Page 1: Interactive Market & EDA Visualizations."""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from ui_helpers import render_corner_logos  # noqa: E402

ROOT = APP_DIR.parent
EDA_PATH = ROOT / "data" / "market_eda.csv"

st.set_page_config(page_title="Market Visualizations", page_icon="📊", layout="wide")
render_corner_logos()
st.title("📊 Market Data Visualizations")
st.caption("Interactive exploration of price trends, volatility, correlations, and Risk/Opportunity base rates.")


@st.cache_data
def load_eda() -> pd.DataFrame:
    df = pd.read_csv(EDA_PATH, parse_dates=["date"])
    return df.sort_values(["ticker", "date"])


if not EDA_PATH.exists():
    st.error(f"Dataset not found: {EDA_PATH}")
    st.stop()

df = load_eda()
all_tickers = sorted(df["ticker"].unique())
stock_tickers = [t for t in all_tickers if t != "^VIX"]

with st.sidebar:
    st.header("Filter")
    selected = st.multiselect("Tickers to Compare", stock_tickers, default=stock_tickers[:6])
    date_min, date_max = df["date"].min().date(), df["date"].max().date()
    date_range = st.date_input("Date Range", value=(date_min, date_max), min_value=date_min, max_value=date_max)

if len(date_range) == 2:
    start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    filtered = df[(df["date"] >= start_d) & (df["date"] <= end_d)]
else:
    filtered = df

# 1. Normalized Price Evolution (Base = 100)
st.subheader("1. Normalized Price Performance (Base = 100)")
if selected:
    sub = filtered[filtered["ticker"].isin(selected)].copy()
    sub["norm_price"] = sub.groupby("ticker")["close"].transform(lambda s: (s / s.iloc[0]) * 100)
    fig_norm = px.line(
        sub,
        x="date",
        y="norm_price",
        color="ticker",
        template="plotly_dark",
        labels={"norm_price": "Indexed Price (Start = 100)", "date": "Date"},
    )
    st.plotly_chart(fig_norm, use_container_width=True)
else:
    st.info("Select at least one ticker in the sidebar to view normalized performance.")

# 2. Risk vs. Return & Target Rates
col1, col2 = st.columns(2)

with col1:
    st.subheader("2. Risk vs. Return Profile")
    stocks_only = filtered[filtered["ticker"] != "^VIX"]
    summary = (
        stocks_only.groupby("ticker", as_index=False)
        .agg(
            mean_daily_return=("return_1d", "mean"),
            daily_volatility=("return_1d", "std"),
            avg_volume=("volume", "mean"),
        )
    )
    summary["annual_return_pct"] = summary["mean_daily_return"] * 252 * 100
    summary["annual_vol_pct"] = summary["daily_volatility"] * (252 ** 0.5) * 100
    fig_rr = px.scatter(
        summary,
        x="annual_vol_pct",
        y="annual_return_pct",
        text="ticker",
        size="avg_volume",
        color="annual_return_pct",
        color_continuous_scale="Tealgrn",
        template="plotly_dark",
        labels={"annual_vol_pct": "Annualized Volatility (%)", "annual_return_pct": "Annualized Return (%)"},
    )
    fig_rr.update_traces(textposition="top center")
    st.plotly_chart(fig_rr, use_container_width=True)

with col2:
    st.subheader("3. Historical Risk & Opportunity Rates")
    rates = (
        filtered.groupby("ticker", as_index=False)[["target_5d_risk", "target_5d_opp"]]
        .mean()
        .melt(id_vars="ticker", var_name="Target", value_name="Rate")
    )
    rates["Target"] = rates["Target"].map({"target_5d_risk": "Risk (>2% Drop)", "target_5d_opp": "Opportunity (>2% Gain)"})
    rates["Rate (%)"] = rates["Rate"] * 100
    fig_rates = px.bar(
        rates,
        x="ticker",
        y="Rate (%)",
        color="Target",
        barmode="group",
        template="plotly_dark",
        color_discrete_map={"Risk (>2% Drop)": "#FF5252", "Opportunity (>2% Gain)": "#00D4AA"},
    )
    st.plotly_chart(fig_rates, use_container_width=True)

# 4. Correlation Heatmap
st.subheader("4. Daily Return Correlation Matrix")
pivot_ret = filtered.pivot(index="date", columns="ticker", values="return_1d")
corr = pivot_ret.corr().round(2)
fig_corr = px.imshow(
    corr,
    text_auto=True,
    color_continuous_scale="RdBu_r",
    zmin=-1,
    zmax=1,
    template="plotly_dark",
    aspect="auto",
)
st.plotly_chart(fig_corr, use_container_width=True)

# 5. VIX Fear Index
if "^VIX" in filtered["ticker"].unique():
    st.subheader("5. Market Fear Index (^VIX) Over Time")
    vix_df = filtered[filtered["ticker"] == "^VIX"]
    fig_vix = px.area(
        vix_df,
        x="date",
        y="close",
        template="plotly_dark",
        color_discrete_sequence=["#FFA726"],
        labels={"close": "VIX Level", "date": "Date"},
    )
    st.plotly_chart(fig_vix, use_container_width=True)
