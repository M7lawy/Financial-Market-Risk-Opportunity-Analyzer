# Financial Market Risk & Opportunity Analyzer

**Digital Egypt Pioneers Initiative (DEPI — Round 5) · Graduation Project**  
Executed by **ITC (Information Technology Colleague)** · Group Code: **`ITC_GHR5_AIS4_S2`** · **December 2026**  
**Instructor:** Eng. Doha Mohamed

🔗 **Live Demo:** https://smartmarketai.streamlit.app/  
📦 **GitHub Repository:** https://github.com/M7lawy/Financial-Market-Risk-Opportunity-Analyzer

---

## Team Members & Roles

| # | Name | Role | Feature Branch |
| :---: | :--- | :--- | :--- |
| **01** | **Mohamed Elmhlawy** *(Team Leader)* | Streamlit Dashboard, GitHub Management & Final Integration | `feature/dashboard` |
| **02** | **Mohaned Hamed** | Market Data API Collection & SQLite Database Design | `feature/api-db` |
| **03** | **Zeyad Elshiekh** | Finviz Web Scraping, Data Cleaning & Feature Engineering | `feature/scraper-features` |
| **04** | **Menaa Sokkar** | Exploratory Data Analysis (EDA) & Interactive Visualizations | `feature/eda` |
| **05** | **Omar Marzouk** | Time-Series Validation, Leakage Prevention & ML Baseline | `feature/ml-baseline` |
| **06** | **Mahmoud Samir** | Multi-Model Comparison, Tuning & Inference Pipeline | `feature/ml-models` |

---

## What It Does

For 15 major market tickers (`SPY`, `QQQ`, `^VIX`, `GLD`, `AAPL`, `MSFT`, `NVDA`, `GOOGL`, `AMZN`, `META`, `JPM`, `BAC`, `XOM`, `JNJ`, `TSLA`) over 5 years (`2021-11-29` to `2026-11-27`, `18,828` daily sessions), the system predicts two 5-trading-day forward probabilities using end-of-day market data:
- **Risk (`target_5d_risk`)**: Probability that the closing price drops by **more than 2%** over the next 5 trading sessions.
- **Opportunity (`target_5d_opp`)**: Probability that the closing price rises by **more than 2%** over the next 5 trading sessions.

---

## Pipeline Architecture

1. **Database Setup (`src/db.py`)**: Initializes SQLite (`data/market_data.db`) with `prices`, `scraped_news`, and `features` tables using composite `(ticker, date)` primary keys to prevent duplicates.
2. **Market Data Collection (`src/collect_api.py`)**: Fetches 5 years of daily OHLCV data from Yahoo Finance (`yfinance`).
3. **News Scraping (`src/scrape.py`)**: Scrapes recent financial headlines from Finviz (`1,400` articles) using `requests` + `BeautifulSoup`.
4. **Feature Engineering (`src/preprocess.py` & `src/ml_pipeline.py`)**: Computes daily/5d/21d log returns, 14d/30d rolling volatility, 10d/50d SMAs, 14d RSI, relative volume, and normalized price/volatility ratios (`price_to_sma10`, `price_to_sma50`, `sma_ratio`, `vol_ratio`) with forward-fill only (`ffill`) to prevent lookahead leakage.
5. **Model Training & Validation (`src/train.py`)**: Evaluates Logistic Regression, Random Forest, Gradient Boosting, and HistGradientBoosting using 5-fold expanding-window time-series cross-validation (80% development / 20% chronological holdout) with `class_weight="balanced"`, saving the best pipelines (`RandomForest`, `max_depth=4`) to `models/best_model.joblib`.
6. **Inference (`src/predict.py`)**: Loads `models/best_model.joblib` and computes live Risk and Opportunity probabilities for any ticker.
7. **Interactive Dashboard (`app/app.py`)**: 4-page dark-mode Streamlit web application with a live market scanner, interactive EDA visualizations, model comparison & permutation feature importance, and project documentation.

---

## Presentations & Reports

- **39-Slide Team Presentation (`.pptx`)**: `reports/Financial_Market_Risk_Opportunity_Presentation_v2.pptx`
- **39-Slide Team Presentation (`.pdf`)**: `reports/Financial_Market_Risk_Opportunity_Presentation_v2.pdf`
- **Project Booklet (`.pdf`)**: `reports/Project_Booklet_DEPI.pdf`
- **Full Project Report**: `reports/project_report.md`

---

## How to Run Locally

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

> **Disclaimer:** This project is for educational and analytical research purposes under DEPI and does not constitute financial or investment advice.
