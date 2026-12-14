
import sqlite3
import logging
from pathlib import Path

import pandas as pd
import numpy as np


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "market_data.db"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def calculate_rsi(close, period=14):
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    # Handle special cases
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50)

    return rsi


def process_ticker(df):
    df = df.sort_values("date").copy()

    # Convert numeric columns
    numeric_columns = ["close", "volume"]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    close = df["close"]

    # Log returns
    df["return_1d"] = np.log(close / close.shift(1))
    df["return_5d"] = np.log(close / close.shift(5))
    df["return_21d"] = np.log(close / close.shift(21))

    # Rolling volatility
    df["volatility_14d"] = df["return_1d"].rolling(14).std()
    df["volatility_30d"] = df["return_1d"].rolling(30).std()

    # Simple moving averages
    df["sma_10"] = close.rolling(10).mean()
    df["sma_50"] = close.rolling(50).mean()

    # RSI
    df["rsi_14"] = calculate_rsi(close, 14)

    # Relative volume
    average_volume = df["volume"].rolling(20).mean()
    df["rel_volume"] = df["volume"] / average_volume

    # Future 5-day return for target calculation
    future_return = close.shift(-5) / close - 1

    df["target_5d_risk"] = np.where(
        future_return.notna(),
        (future_return < -0.02).astype(int),
        np.nan
    )

    df["target_5d_opp"] = np.where(
        future_return.notna(),
        (future_return > 0.02).astype(int),
        np.nan
    )

    # Forward fill only (never use bfill)
    feature_columns = [
        "close",
        "return_1d",
        "return_5d",
        "return_21d",
        "volatility_14d",
        "volatility_30d",
        "sma_10",
        "sma_50",
        "rsi_14",
        "rel_volume"
    ]

    df[feature_columns] = df[feature_columns].ffill()

    return df


def main():
    if not DB_PATH.exists():
        logging.error(f"Database not found: {DB_PATH}")
        return

    conn = sqlite3.connect(DB_PATH)

    try:
        prices = pd.read_sql_query(
            "SELECT ticker, date, close, volume FROM prices",
            conn
        )

        if prices.empty:
            logging.error("No price data found!")
            return

        # Load daily news counts
        news = pd.read_sql_query(
            """
            SELECT ticker, date, COUNT(*) AS news_count
            FROM scraped_news
            GROUP BY ticker, date
            """,
            conn
        )

        prices["date"] = pd.to_datetime(prices["date"])
        news["date"] = pd.to_datetime(news["date"])


        # Map each news article to the next available trading day
        news_counts = []

        for ticker in prices["ticker"].unique():
            ticker_prices = prices[
                prices["ticker"] == ticker
            ].copy()

            ticker_news = news[
                news["ticker"] == ticker
            ].copy()

            trading_dates = (
                ticker_prices["date"]
                .sort_values()
                .drop_duplicates()
                .to_numpy()
            )

            if len(trading_dates) == 0:
                continue

            news_dates = ticker_news["date"].to_numpy()

            # Find first trading date >= news publication date
            positions = np.searchsorted(
                trading_dates,
                news_dates,
                side="left"
            )

            valid = positions < len(trading_dates)

            ticker_news = ticker_news.loc[valid].copy()
            positions = positions[valid]

            ticker_news["date"] = trading_dates[positions]

            news_counts.append(
                ticker_news.groupby(
                    ["ticker", "date"],
                    as_index=False
                )["news_count"].sum()
            )

        if news_counts:
            mapped_news = pd.concat(
                news_counts,
                ignore_index=True
            )
        else:
            mapped_news = pd.DataFrame(
                columns=["ticker", "date", "news_count"]
            )

        # Merge mapped news counts with prices
        data = prices.merge(
            mapped_news,
            on=["ticker", "date"],
            how="left"
        )

        # No articles on a date means zero news
        data["news_count"] = (
            data["news_count"].fillna(0).astype(int)
        )


        results = []

        tickers = sorted(data["ticker"].unique())

        logging.info(f"Processing {len(tickers)} tickers")

        for ticker in tickers:
            logging.info(f"Processing {ticker}")

            ticker_data = data[data["ticker"] == ticker].copy()

            ticker_data = process_ticker(ticker_data)

            ticker_data["date"] = (
                ticker_data["date"].dt.strftime("%Y-%m-%d")
            )

            columns = [
                "ticker",
                "date",
                "close",
                "news_count",
                "return_1d",
                "return_5d",
                "return_21d",
                "volatility_14d",
                "volatility_30d",
                "sma_10",
                "sma_50",
                "rsi_14",
                "rel_volume",
                "target_5d_risk",
                "target_5d_opp"
            ]

            results.append(ticker_data[columns])

        final_df = pd.concat(results, ignore_index=True)

        # Convert NaN values to None for SQLite
        final_df = final_df.replace({np.nan: None})

        records = list(final_df.itertuples(index=False, name=None))

        cursor = conn.cursor()

        cursor.executemany(
            """
            INSERT OR REPLACE INTO features (
                ticker, date, close, news_count,
                return_1d, return_5d, return_21d,
                volatility_14d, volatility_30d,
                sma_10, sma_50, rsi_14, rel_volume,
                target_5d_risk, target_5d_opp
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records
        )

        conn.commit()

        logging.info(
            f"Preprocessing completed! "
            f"Inserted/updated {len(records)} feature records."
        )

    except Exception:
        conn.rollback()
        logging.exception("Preprocessing failed!")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
