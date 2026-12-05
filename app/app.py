"""Main Streamlit page: Financial Market Risk & Opportunity Analyzer."""

import sqlite3
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
SRC_DIR = ROOT / "src"
for p in (APP_DIR, SRC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from predict import available_tickers, latest_features, predict_probabilities  # noqa: E402
from ui_helpers import render_corner_logos  # noqa: E402

DB_PATH = ROOT / "data" / "market_data.db"

st.set_page_config(
    page_title="Market Risk & Opportunity Analyzer",
    page_icon="📈",
    layout="wide",
)
render_corner_logos()


@st.cache_data(ttl=300)
def load_ticker_history(ticker: str) -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            """
            SELECT date, close, sma_10, sma_50, rsi_14, volatility_14d, volatility_30d, rel_volume
            FROM features
            WHERE ticker = ?
            ORDER BY date
            """,
            conn,
            params=(ticker,),
        )
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(ttl=300)
def load_ticker_news(ticker: str, limit: int = 10) -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(
            """
            SELECT date, title, source, link
            FROM scraped_news
            WHERE ticker = ?
            ORDER BY date DESC
            LIMIT ?
            """,
            conn,
            params=(ticker, limit),
        )


def signal_label(risk_pct: float, opp_pct: float) -> str:
    diff = opp_pct - risk_pct
    if risk_pct >= 55 and diff <= -10:
        return "🔴 Elevated Risk"
    if opp_pct >= 55 and diff >= 10:
        return "🟢 Elevated Opportunity"
    return "🟡 Balanced / Neutral"


st.title("📈 Financial Market Risk & Opportunity Analyzer")
st.caption("5-day forward probability of >2% downside risk vs. >2% upside opportunity, using end-of-day market features.")

tickers = available_tickers()
if not tickers:
    st.error("No tickers found in the database. Run `src/collect_api.py` and `src/preprocess.py` first.")
    st.stop()

with st.sidebar:
    st.header("Controls")
    selected_ticker = st.selectbox("Select Ticker", tickers, index=0)
    lookback_days = st.slider("Chart Lookback (Trading Days)", min_value=60, max_value=1250, value=252, step=30)

# Live prediction for selected ticker
latest = latest_features(selected_ticker)
probs = predict_probabilities(latest)
risk_pct = probs["risk_pct"]
opp_pct = probs["opportunity_pct"]

st.subheader(f"{selected_ticker} — Latest Session ({latest['date']})")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Close Price", f"${latest['close']:.2f}", f"{latest['return_1d'] * 100:+.2f}% (1d)")
c2.metric("5-Day Risk Prob (>2% Drop)", f"{risk_pct:.1f}%")
c3.metric("5-Day Opportunity Prob (>2% Gain)", f"{opp_pct:.1f}%")
c4.metric("14-Day RSI", f"{latest['rsi_14']:.1f}")
c5.metric("Signal", signal_label(risk_pct, opp_pct))

# Price + Moving Averages chart
hist = load_ticker_history(selected_ticker).tail(lookback_days)
fig = go.Figure()
fig.add_trace(go.Scatter(x=hist["date"], y=hist["close"], name="Close", line=dict(color="#00D4AA", width=2)))
fig.add_trace(go.Scatter(x=hist["date"], y=hist["sma_10"], name="SMA 10", line=dict(color="#FFA726", width=1.4, dash="dot")))
fig.add_trace(go.Scatter(x=hist["date"], y=hist["sma_50"], name="SMA 50", line=dict(color="#AB47BC", width=1.4, dash="dash")))
fig.update_layout(
    template="plotly_dark",
    title=f"{selected_ticker} Price & Moving Averages (Last {len(hist)} Sessions)",
    xaxis_title="Date",
    yaxis_title="Price ($)",
    height=420,
    margin=dict(l=20, r=20, t=45, b=20),
)
st.plotly_chart(fig, use_container_width=True)

# Market Scanner across all tickers
st.subheader("All Tickers — Latest 5-Day Risk & Opportunity Scanner")
scanner_rows = []
for t in tickers:
    row = latest_features(t)
    p = predict_probabilities(row)
    scanner_rows.append({
        "Ticker": t,
        "Date": row["date"],
        "Close": round(float(row["close"]), 2),
        "1D Return (%)": round(float(row["return_1d"]) * 100, 2),
        "RSI (14)": round(float(row["rsi_14"]), 1),
        "Volatility (30D)": round(float(row["volatility_30d"]) * 100, 2),
        "Risk Prob (%)": p["risk_pct"],
        "Opportunity Prob (%)": p["opportunity_pct"],
        "Signal": signal_label(p["risk_pct"], p["opportunity_pct"]),
    })

scanner_df = pd.DataFrame(scanner_rows).sort_values("Risk Prob (%)", ascending=False)
st.dataframe(scanner_df, use_container_width=True, hide_index=True)

# Latest scraped news for selected ticker
st.subheader(f"Recent News Headlines — {selected_ticker}")
news_df = load_ticker_news(selected_ticker)
if news_df.empty:
    st.info(f"No scraped news headlines stored for {selected_ticker}.")
else:
    st.dataframe(
        news_df,
        use_container_width=True,
        hide_index=True,
        column_config={"link": st.column_config.LinkColumn("Article Link")},
    )
