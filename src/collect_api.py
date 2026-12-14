import time
import yfinance as yf
import pandas as pd

try:
    from src.db import get_connection, init_db
except ImportError:
    from db import get_connection, init_db

TICKERS = [
    "SPY", "QQQ", "^VIX", "GLD", "AAPL",
    "MSFT", "NVDA", "GOOGL", "AMZN", "META",
    "JPM", "BAC", "XOM", "JNJ", "TSLA"
]


def fetch_and_store_prices(tickers=TICKERS, period="5y"):
    init_db()
    conn = get_connection()
    cursor = conn.cursor()

    total_rows = 0

    for ticker in tickers:
        print(f"Fetching 5y daily data for {ticker}...")
        try:
            stock = yf.Ticker(ticker)
            df = stock.history(period=period, interval="1d")

            if df.empty:
                print(f"Warning: No data found for {ticker}")
                continue

            records = []
            for date_idx, row in df.iterrows():
                date_str = date_idx.strftime("%Y-%m-%d")
                records.append((
                    ticker,
                    date_str,
                    float(row["Open"]) if pd.notna(row["Open"]) else None,
                    float(row["High"]) if pd.notna(row["High"]) else None,
                    float(row["Low"]) if pd.notna(row["Low"]) else None,
                    float(row["Close"]) if pd.notna(row["Close"]) else None,
                    int(row["Volume"]) if pd.notna(row["Volume"]) else None,
                ))

            cursor.executemany("""
                INSERT OR REPLACE INTO prices (ticker, date, open, high, low, close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, records)

            conn.commit()
            total_rows += len(records)
            print(f"Saved {len(records)} rows for {ticker}.")

        except Exception as e:
            print(f"Error fetching {ticker}: {e}")

        time.sleep(1)

    conn.close()
    print(f"\nDone! Total rows processed: {total_rows}")


if __name__ == "__main__":
    fetch_and_store_prices()