# Financial Market Risk & Opportunity Analyzer

**DEPI Final Project** — An end-to-end financial data engineering, exploratory analysis, machine learning, and interactive Streamlit dashboard project.

## What It Does

For 15 major market tickers (`SPY`, `QQQ`, `^VIX`, `GLD`, `AAPL`, `MSFT`, `NVDA`, `GOOGL`, `AMZN`, `META`, `JPM`, `BAC`, `XOM`, `JNJ`, `TSLA`), the system predicts two 5-trading-day forward probabilities using end-of-day market data:
- **Risk (`target_5d_risk`)**: Probability that the closing price drops by **more than 2%** over the next 5 trading sessions.
- **Opportunity (`target_5d_opp`)**: Probability that the closing price rises by **more than 2%** over the next 5 trading sessions.

## Pipeline Architecture

1. **Database Setup (`src/db.py`)**: Initializes SQLite (`data/market_data.db`) with `prices`, `scraped_news`, and `features` tables.
2. **Market Data Collection (`src/collect_api.py`)**: Fetches 5 years of daily OHLCV data from Yahoo Finance (`yfinance`).
3. **News Scraping (`src/scrape.py`)**: Scrapes recent financial headlines from Finviz using `requests` + `BeautifulSoup`.
4. **Feature Engineering (`src/preprocess.py` & `src/ml_pipeline.py`)**: Computes daily/5d/21d log returns, 14d/30d rolling volatility, 10d/50d SMAs, 14d RSI, relative volume, and normalized price/volatility ratios (`price_to_sma10`, `price_to_sma50`, `sma_ratio`, `vol_ratio`).
5. **Model Training & Validation (`src/train.py`)**: Evaluates Logistic Regression, Random Forest, Gradient Boosting, and HistGradientBoosting using 5-fold expanding-window time-series cross-validation (80% development / 20% chronological holdout) with balanced class weights, saving the best pipelines to `models/best_model.joblib`.
6. **Inference (`src/predict.py`)**: Loads `models/best_model.joblib` and computes live Risk and Opportunity probabilities for any ticker.
7. **Interactive Dashboard (`app/app.py`)**: Multi-page dark-mode Streamlit web application with a live market scanner, interactive EDA visualizations, model comparison & feature importance, and project documentation.

## How to Run

```bash
pip install -r requirements.txt

# (Optional) Refresh data and retrain models
python src/collect_api.py
python src/scrape.py
python src/preprocess.py
python src/train.py

# Launch the Streamlit dashboard
streamlit run app/app.py
```
