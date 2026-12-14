# Financial Market Risk & Opportunity Analyzer — Full Project Report

## 1. Project Overview
The **Financial Market Risk & Opportunity Analyzer** (DEPI Final Project) is an end-to-end data engineering, exploratory data analysis, machine learning, and interactive visualization system. Given daily end-of-day market data for 15 major tickers (`SPY`, `QQQ`, `^VIX`, `GLD`, `AAPL`, `MSFT`, `NVDA`, `GOOGL`, `AMZN`, `META`, `JPM`, `BAC`, `XOM`, `JNJ`, `TSLA`), it predicts two 5-trading-day forward probabilities:

- **5-Day Risk (`target_5d_risk`)**: Probability that the closing price will drop by **more than 2%** over the next 5 trading sessions.
- **5-Day Opportunity (`target_5d_opp`)**: Probability that the closing price will rise by **more than 2%** over the next 5 trading sessions.

---

## 2. End-to-End Pipeline (Start to Finish)

### Step 1: Database Initialization (`src/db.py`)
- Sets up a SQLite database at `data/market_data.db` with three tables:
  - `prices` (`ticker`, `date`, `open`, `high`, `low`, `close`, `volume`)
  - `scraped_news` (`ticker`, `date`, `title`, `source`, `link`)
  - `features` (computed technical indicators, `news_count`, and the two binary targets)

### Step 2: Market Data Collection (`src/collect_api.py`)
- Uses `yfinance` to download 5 years of daily OHLCV market data for all 15 tickers.
- Stores **18,828 rows** spanning **2021-11-29 to 2026-11-27** into the `prices` table.

### Step 3: Financial News Scraping (`src/scrape.py`)
- Uses `requests` and `BeautifulSoup` to scrape recent financial news headlines from Finviz (`https://finviz.com/quote.ashx`).
- Parses publication dates and publisher domains and stores **1,400 articles** in `scraped_news` (deduplicated via `INSERT OR IGNORE`).

### Step 4: Feature Engineering & Preprocessing (`src/preprocess.py` & `src/ml_pipeline.py`)
- Computes 10 base market features per ticker (strictly backward-looking, forward-fill only to prevent lookahead leakage):
  - `close`, `return_1d`, `return_5d`, `return_21d` (log returns)
  - `volatility_14d`, `volatility_30d` (rolling return standard deviation)
  - `sma_10`, `sma_50` (10-day and 50-day simple moving averages)
  - `rsi_14` (14-day Relative Strength Index)
  - `rel_volume` (volume divided by 20-day average volume)
- Maps `scraped_news` counts to the next available trading session, though `ml_pipeline.py` excludes `news_count` from model training because historical Finviz timestamps do not guarantee availability before the closing bell.
- Adds 4 normalized technical ratio features in `add_derived_features()` (`src/ml_pipeline.py`):
  - `price_to_sma10 = close / sma_10 - 1`
  - `price_to_sma50 = close / sma_50 - 1`
  - `sma_ratio = sma_10 / sma_50 - 1`
  - `vol_ratio = volatility_14d / volatility_30d`

### Step 5: Chronological Validation & Model Selection (`src/ml_pipeline.py` & `src/train.py`)
- Splits unique trading dates chronologically: **80% development** and **20% final holdout** (with 5-fold expanding-window `TimeSeriesSplit` inside development).
- Enforces strict horizon safety: a training row is eligible only if its 5th future trading session (`label_end`) occurs strictly before evaluation begins.
- Compares 4 classifiers (`LogisticRegression`, `RandomForest`, `GradientBoosting`, `HistGradientBoosting`) wrapped in a fold-local `SimpleImputer(strategy="median")` + `StandardScaler` pipeline.
- Uses `class_weight="balanced"` on Logistic Regression, Random Forest, and HistGradientBoosting to address the ~28–30% positive class imbalance.

#### Model Comparison Results (`models/model_comparison.csv`)
| Target | Model | Params | CV ROC-AUC (± SD) | Holdout ROC-AUC | Holdout Precision | Holdout Recall | Holdout F1 | Selected |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Risk** | **RandomForest** | `max_depth=4` | **0.6058 ± 0.0288** | 0.5815 | 0.3299 | 0.6559 | **0.4390** | **Yes** |
| Risk | HistGradientBoosting | `lr=0.03, max_depth=3` | 0.5968 ± 0.0339 | 0.5773 | 0.3244 | 0.5994 | 0.4209 | No |
| Risk | LogisticRegression | `C=0.1` | 0.5934 ± 0.0345 | 0.5820 | 0.3407 | 0.3012 | 0.3197 | No |
| Risk | GradientBoosting | `lr=0.03, max_depth=2` | 0.5930 ± 0.0304 | 0.5682 | 0.5634 | 0.0390 | 0.0729 | No |
| **Opportunity** | **RandomForest** | `max_depth=4` | **0.5913 ± 0.0213** | 0.5746 | 0.3311 | 0.5872 | **0.4235** | **Yes** |
| Opportunity | GradientBoosting | `lr=0.03, max_depth=2` | 0.5890 ± 0.0197 | 0.5687 | 0.5000 | 0.0009 | 0.0018 | No |
| Opportunity | HistGradientBoosting | `lr=0.03, max_depth=3` | 0.5808 ± 0.0272 | 0.5625 | 0.3244 | 0.5474 | 0.4074 | No |
| Opportunity | LogisticRegression | `C=0.1` | 0.5700 ± 0.0414 | 0.5797 | 0.3630 | 0.3650 | 0.3640 | No |

**Why RandomForest (`max_depth=4`, `min_samples_leaf=50`, `class_weight="balanced"`) was selected:**
1. Highest mean 5-fold CV ROC-AUC for both Risk (`0.6058`) and Opportunity (`0.5913`), with low fold-to-fold variance.
2. Highest Holdout F1 for both Risk (`0.4390`) and Opportunity (`0.4235`), fixing the near-zero recall seen in unbalanced models.
3. Shallow depth (`max_depth=4`) and large leaf size (`min_samples_leaf=50`) prevent overfitting on noisy financial time series.

### Step 6: Inference & Interactive Streamlit Dashboard (`src/predict.py` & `app/`)
- `src/predict.py` exposes `available_tickers()`, `latest_features(ticker)`, and `predict_probabilities(stock_data)` using the saved `models/best_model.joblib`.
- The dark-mode Streamlit web app (`app/app.py` + `app/pages/`) provides:
  - **Main Page (`app/app.py`)**: Live ticker selector, 5-day Risk & Opportunity probabilities, signal indicator, interactive Price + SMA10/SMA50 chart, all-ticker market scanner, and latest scraped news.
  - **Page 1 (`app/pages/1_Market_Visualizations.py`)**: Normalized price performance, Risk vs. Return scatter, historical target rates, daily return correlation heatmap, and VIX fear index.
  - **Page 2 (`app/pages/2_Model_Comparison.py`)**: Model comparison table, CV ROC-AUC and Holdout F1 charts, selection rationale, and permutation feature importance.
  - **Page 3 (`app/pages/3_Project_README.py`)**: Live database stats and full project README.

---

## 3. Fixes & Improvements Applied
1. **Path & Import Fixes**:
   - Updated `src/db.py` to resolve `data/market_data.db` relative to the project root instead of the current working directory.
   - Updated `src/collect_api.py` so `from db import ...` works both when run directly and when imported as `src.collect_api`.
   - Fixed the broken `"market_eda.csv"` path in `notebooks/market_visualization_final.ipynb` to resolve `data/market_eda.csv` or `../data/market_eda.csv`.
   - Fixed the notebook filename reference in `reports/ml_validation.md` (`ml_baseline_english.ipynb`).
   - Synced `model_comparison.csv` and `feature_importance.csv` between `models/` and `data/`.
2. **Dependencies**: Populated `requirements.txt` with all required packages.
3. **Model Improvements**: Added 4 normalized ratio features (`price_to_sma10`, `price_to_sma50`, `sma_ratio`, `vol_ratio`) and `class_weight="balanced"`, boosting Risk F1 from `0.086` to `0.439` and Opportunity F1 from `0.000` to `0.424`.
4. **Streamlit Web App**: Built a clean, dark-mode, 4-page Streamlit application with zero hardcoded data.

---

## 4. Technologies Used
- **Language**: Python 3.12
- **Data & Storage**: `pandas`, `numpy`, `sqlite3`
- **Data Collection**: `yfinance`, `requests`, `beautifulsoup4`
- **Machine Learning**: `scikit-learn`, `joblib`
- **Visualization & UI**: `streamlit`, `plotly`, `matplotlib`, `seaborn`
