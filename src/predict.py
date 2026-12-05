"""Prediction helpers for the Streamlit dashboard.

    from predict import predict_probabilities, latest_features
    predict_probabilities(latest_features("AAPL"))
    # {"risk_pct": 31.4, "opportunity_pct": 27.9}
"""

import sqlite3
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ml_pipeline import add_derived_features  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
DB_PATH = ROOT / "data" / "market_data.db"


@lru_cache(maxsize=1)
def _bundle():
    return joblib.load(MODEL_PATH)


def predict_probabilities(stock_data):
    """stock_data: dict, one-row DataFrame, or Series holding the model's feature columns.

    Returns the probability (in %) of a >2% drop (risk) and a >2% rise (opportunity)
    over the next five trading sessions.
    """
    bundle = _bundle()
    if isinstance(stock_data, pd.Series):
        stock_data = stock_data.to_frame().T
    row = pd.DataFrame([stock_data]) if isinstance(stock_data, dict) else stock_data.tail(1)
    row = add_derived_features(row)
    missing = set(bundle["features"]) - set(row.columns)
    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")
    X = row[bundle["features"]].astype(float)
    return {
        "risk_pct": round(float(bundle["pipelines"]["Risk"].predict_proba(X)[0, 1]) * 100, 1),
        "opportunity_pct": round(float(bundle["pipelines"]["Opportunity"].predict_proba(X)[0, 1]) * 100, 1),
    }


def available_tickers(db_path=DB_PATH):
    """Return sorted list of tickers stored in the features table."""
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query("SELECT DISTINCT ticker FROM features ORDER BY ticker", conn)
    return df["ticker"].tolist()


def latest_features(ticker, db_path=DB_PATH):
    """Most recent feature row for a ticker from the features table."""
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM features WHERE ticker = ? ORDER BY date DESC LIMIT 1", conn, params=(ticker,)
        )
    if df.empty:
        raise ValueError(f"No data for {ticker}")
    return df.iloc[0]
