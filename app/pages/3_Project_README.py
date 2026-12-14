"""Page 3: Project README & Pipeline Documentation."""

import sqlite3
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from ui_helpers import render_corner_logos  # noqa: E402

ROOT = APP_DIR.parent
DB_PATH = ROOT / "data" / "market_data.db"
README_PATH = ROOT / "README.md"

st.set_page_config(page_title="Project README", page_icon="📘", layout="wide")
render_corner_logos()
st.title("📘 Project Documentation & README")

if DB_PATH.exists():
    with sqlite3.connect(DB_PATH) as conn:
        stats = pd.read_sql_query(
            "SELECT COUNT(*) AS rows, COUNT(DISTINCT ticker) AS tickers, MIN(date) AS min_d, MAX(date) AS max_d FROM features",
            conn,
        ).iloc[0]
        news_cnt = pd.read_sql_query("SELECT COUNT(*) AS cnt FROM scraped_news", conn).iloc[0]["cnt"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Feature Rows", f"{int(stats['rows']):,}")
    c2.metric("Tracked Tickers", int(stats["tickers"]))
    c3.metric("Date Span", f"{stats['min_d']} → {stats['max_d']}")
    c4.metric("Scraped News Articles", f"{int(news_cnt):,}")

if README_PATH.exists():
    st.markdown(README_PATH.read_text(encoding="utf-8"))
else:
    st.info("README.md not found in project root.")
