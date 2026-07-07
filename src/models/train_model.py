"""
Trains a model to predict whether a stock will outperform a benchmark
(e.g. the S&P 500) over the next N trading days, using the combined
technical + fundamental + sentiment feature set.

IMPORTANT: splits train/test chronologically, never randomly —
a random split leaks future information into training and produces
misleadingly high accuracy.
"""

import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from config.settings import PREDICTION_HORIZON_DAYS, TRAIN_TEST_SPLIT_DATE


def create_labels(df: pd.DataFrame, benchmark_returns: pd.Series,
                   horizon: int = PREDICTION_HORIZON_DAYS) -> pd.Series:
    """
    Label = 1 if the stock's forward return over `horizon` days beats
    the benchmark's forward return over the same period, else 0.
    """
    stock_fwd_return = df["Close"].shift(-horizon) / df["Close"] - 1
    bench_fwd_return = benchmark_returns.shift(-horizon) / benchmark_returns - 1
    return (stock_fwd_return > bench_fwd_return).astype(int)


def chronological_split(df: pd.DataFrame, split_date: str = TRAIN_TEST_SPLIT_DATE):
    """Splits a DataFrame by date, never by random shuffling."""
    train = df[df["Date"] < split_date]
    test = df[df["Date"] >= split_date]
    return train, test


def train_model(train_df: pd.DataFrame, feature_cols: list, label_col: str = "label"):
    """Trains an XGBoost classifier on the given feature columns."""
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
    )
    model.fit(train_df[feature_cols], train_df[label_col])
    return model


def evaluate_model(model, test_df: pd.DataFrame, feature_cols: list, label_col: str = "label"):
    """Prints accuracy and a classification report on the held-out test set."""
    preds = model.predict(test_df[feature_cols])
    print("Accuracy:", accuracy_score(test_df[label_col], preds))
    print(classification_report(test_df[label_col], preds))
    return preds


if __name__ == "__main__":
    print("Load your feature-engineered DataFrame, add labels, then call "
          "train_model() and evaluate_model(). See README.md for the full workflow.")
