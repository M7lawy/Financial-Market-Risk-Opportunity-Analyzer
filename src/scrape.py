
import sqlite3
import time
import logging
from pathlib import Path
from datetime import datetime, timedelta
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup


# ==========================================
# Project Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "market_data.db"

FINVIZ_URL = "https://finviz.com/quote.ashx"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9"
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


# ==========================================
# Get Tickers
# ==========================================

def get_tickers(conn):
    """Get all tickers from the prices table."""

    cursor = conn.cursor()

    cursor.execute(
        "SELECT DISTINCT ticker FROM prices ORDER BY ticker"
    )

    return [row[0] for row in cursor.fetchall()]


# ==========================================
# Parse News Dates
# ==========================================


def parse_news_date(date_text, previous_date=None):
    """Parse Finviz dates, including date-time and time-only rows."""

    date_text = date_text.strip()

    today = datetime.now().date()

    if date_text.lower().startswith("today"):
        return today.isoformat()

    if date_text.lower().startswith("yesterday"):
        return (today - timedelta(days=1)).isoformat()

    # Extract the date part before the time
    date_part = date_text.split()[0]

    for fmt in ("%b-%d-%y", "%b-%d-%Y", "%Y-%m-%d"):
        try:
            parsed = datetime.strptime(date_part, fmt)
            return parsed.date().isoformat()
        except ValueError:
            continue

    # Time-only rows inherit the previous explicit date
    if previous_date:
        return previous_date

    return None


# ==========================================
# Scrape News
# ==========================================

def scrape_ticker(session, ticker):
    """Scrape available financial news for one ticker."""

    params = {
        "t": ticker,
        "p": "d"
    }

    response = session.get(
        FINVIZ_URL,
        params=params,
        headers=HEADERS,
        timeout=20
    )

    response.raise_for_status()

    soup = BeautifulSoup(
        response.text,
        "html.parser"
    )

    news_table = soup.find(
        "table",
        id="news-table"
    )

    if news_table is None:

        logging.warning(
            "No news table found for %s",
            ticker
        )

        return []

    news_items = []
    previous_date = None

    for row in news_table.find_all("tr"):

        cells = row.find_all("td")

        if len(cells) < 2:
            continue

        date_text = cells[0].get_text(
            " ",
            strip=True
        )

        link_tag = cells[1].find(
            "a",
            href=True
        )

        if not link_tag:
            continue

        title = link_tag.get_text(
            " ",
            strip=True
        )

        link = link_tag["href"].strip()

        if not title or not link:
            continue

        # Parse publication date
        news_date = parse_news_date(
            date_text,
            previous_date
        )

        if news_date is None:

            logging.warning(
                "Skipping article with unknown date for %s: %s",
                ticker,
                date_text
            )

            continue

        previous_date = news_date

        # Extract publisher domain
        parsed_url = urlparse(link)

        source = parsed_url.netloc.lower()

        if source.startswith("www."):
            source = source[4:]

        if not source:
            source = "Unknown"

        news_items.append((
            ticker,
            news_date,
            title,
            source,
            link
        ))

    return news_items


# ==========================================
# Save News to SQLite
# ==========================================

def save_news(conn, news_items):
    """Save news while avoiding duplicate records."""

    if not news_items:
        return 0

    cursor = conn.cursor()

    cursor.executemany(
        """
        INSERT OR IGNORE INTO scraped_news
        (ticker, date, title, source, link)
        VALUES (?, ?, ?, ?, ?)
        """,
        news_items
    )

    inserted = cursor.rowcount

    conn.commit()

    return inserted


# ==========================================
# Main Function
# ==========================================

def main():

    if not DB_PATH.exists():

        logging.error(
            "Database not found: %s",
            DB_PATH
        )

        return

    conn = sqlite3.connect(DB_PATH)

    session = requests.Session()

    try:

        tickers = get_tickers(conn)

        logging.info(
            "Found %d tickers",
            len(tickers)
        )

        total_inserted = 0

        for index, ticker in enumerate(
            tickers,
            start=1
        ):

            logging.info(
                "[%d/%d] Scraping %s",
                index,
                len(tickers),
                ticker
            )

            try:

                news_items = scrape_ticker(
                    session,
                    ticker
                )

                inserted = save_news(
                    conn,
                    news_items
                )

                total_inserted += inserted

                logging.info(
                    "%s: Found %d articles, inserted %d new articles",
                    ticker,
                    len(news_items),
                    inserted
                )

            except requests.RequestException as error:

                logging.error(
                    "Request failed for %s: %s",
                    ticker,
                    error
                )

            except Exception:

                logging.exception(
                    "Unexpected error for %s",
                    ticker
                )

            # Avoid sending requests too quickly
            if index < len(tickers):
                time.sleep(2)

        logging.info(
            "Scraping completed. Total new articles: %d",
            total_inserted
        )

    finally:

        session.close()
        conn.close()


if __name__ == "__main__":
    main()
