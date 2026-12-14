from pathlib import Path
import sqlite3

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = str(DATA_DIR / "market_data.db")


def get_connection():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prices (
            ticker TEXT NOT NULL,
            date TEXT NOT NULL,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume INTEGER,
            PRIMARY KEY (ticker, date)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scraped_news (
            ticker TEXT NOT NULL,
            date TEXT NOT NULL,
            title TEXT NOT NULL,
            source TEXT,
            link TEXT,
            PRIMARY KEY (ticker, date, title)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS features (
            ticker TEXT NOT NULL,
            date TEXT NOT NULL,
            close REAL,
            news_count INTEGER,
            return_1d REAL,
            return_5d REAL,
            return_21d REAL,
            volatility_14d REAL,
            volatility_30d REAL,
            sma_10 REAL,
            sma_50 REAL,
            rsi_14 REAL,
            rel_volume REAL,
            target_5d_risk INTEGER,
            target_5d_opp INTEGER,
            PRIMARY KEY (ticker, date)
        )
    """)

    conn.commit()
    conn.close()
    print(f"Database initialized successfully at: {DB_PATH}")


if __name__ == "__main__":
    init_db()