"""Shared chronological evaluation for the two five-session targets."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


BASE_FEATURES = [
    "close", "return_1d", "return_5d", "return_21d", "volatility_14d",
    "volatility_30d", "sma_10", "sma_50", "rsi_14", "rel_volume",
]
DERIVED_FEATURES = [
    "price_to_sma10", "price_to_sma50", "sma_ratio", "vol_ratio",
]
FEATURES = BASE_FEATURES + DERIVED_FEATURES
TARGETS = {"Risk": "target_5d_risk", "Opportunity": "target_5d_opp"}


def add_derived_features(frame):
    """Add simple normalized price and volatility ratios from existing columns."""
    out = frame.copy()
    out["price_to_sma10"] = out["close"] / out["sma_10"].replace(0, np.nan) - 1
    out["price_to_sma50"] = out["close"] / out["sma_50"].replace(0, np.nan) - 1
    out["sma_ratio"] = out["sma_10"] / out["sma_50"].replace(0, np.nan) - 1
    out["vol_ratio"] = out["volatility_14d"] / out["volatility_30d"].replace(0, np.nan)
    return out


def load_features(path):
    """Read the original CSV, retaining all sessions for horizon calculation."""
    frame = pd.read_csv(path, parse_dates=["date"], dtype={"ticker": "string"})
    required = {"ticker", "date", *BASE_FEATURES, *TARGETS.values()}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if (frame.empty or frame[["ticker", "date"]].isna().any().any()
            or frame.duplicated(["ticker", "date"]).any()):
        raise ValueError("Expected one row per ticker and trading date.")
    frame = frame.sort_values(["ticker", "date"]).reset_index(drop=True)
    frame = add_derived_features(frame)
    # Find the fifth session for each ticker before dropping rows with missing labels.
    frame["label_end"] = frame.groupby("ticker")["date"].shift(-5)
    frame[FEATURES] = frame[FEATURES].replace([np.inf, -np.inf], np.nan)
    for target in TARGETS.values():
        known = frame[target].notna()
        if not frame.loc[known, target].isin([0, 1]).all():
            raise ValueError(f"{target} must contain only 0, 1 or missing values.")
        if frame.loc[known, "label_end"].isna().any():
            raise ValueError(f"{target} contains labels without a five-session horizon.")
    return frame


def make_splits(frame):
    """Return five expanding splits and the final holdout as row-index pairs."""
    dates = pd.Index(frame["date"].unique()).sort_values()
    cutoff = int(len(dates) * 0.8)
    development, holdout = dates[:cutoff], dates[cutoff:]

    def split(train_dates, test_dates):
        start = test_dates[0]
        # Keep a training row only if its label is known before evaluation starts.
        train = frame.index[frame["date"].isin(train_dates) & frame["label_end"].lt(start)]
        test = frame.index[frame["date"].isin(test_dates)]
        return train, test

    folds = []
    for train_idx, valid_idx in TimeSeriesSplit(n_splits=5).split(development):
        train_dates, valid_dates = development[train_idx], development[valid_idx]
        # Keep validation labels out of the final holdout period.
        train, valid = split(train_dates, valid_dates)
        valid = valid[frame.loc[valid, "label_end"].lt(holdout[0])]
        folds.append((train, valid))
    return folds, split(development, holdout)


def build_pipeline(estimator=None):
    """Use the same fold-local preprocessing for each classifier."""
    if estimator is None:
        estimator = LogisticRegression(max_iter=1000)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clone(estimator))


def evaluate_split(frame, target, split, estimator=None):
    """Fit on one split and return metrics for the positive class."""
    train_idx, test_idx = split
    train = frame.loc[train_idx].dropna(subset=[target])
    test = frame.loc[test_idx].dropna(subset=[target])
    if train[target].nunique() < 2 or test.empty:
        raise ValueError(f"Insufficient labeled data for {target} in this split.")
    actual = test[target].astype(int)
    model = build_pipeline(estimator)
    model.fit(train[FEATURES], train[target].astype(int))
    probability = model.predict_proba(test[FEATURES])[:, 1]
    predicted = model.predict(test[FEATURES])
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "train_rows": len(train), "test_rows": len(test),
        "positive_rate": actual.mean(),
        "roc_auc": roc_auc_score(actual, probability) if actual.nunique() == 2 else np.nan,
        "average_precision": average_precision_score(actual, probability)
        if actual.nunique() == 2 else np.nan,
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }
