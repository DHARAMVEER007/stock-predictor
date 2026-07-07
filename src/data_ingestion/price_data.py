"""
Pulls price/volume history and basic fundamentals for a list of tickers using yfinance.
Run directly to fetch and cache data locally as CSV files in data/raw/.
"""

import yfinance as yf
import pandas as pd
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from config.settings import DEFAULT_TICKERS, HISTORY_YEARS, RAW_DATA_DIR


def fetch_price_history(ticker: str, years: int = HISTORY_YEARS) -> pd.DataFrame:
    """Fetch daily OHLCV history for a single ticker."""
    stock = yf.Ticker(ticker)
    df = stock.history(period=f"{years}y")
    df.reset_index(inplace=True)
    df["ticker"] = ticker
    return df


def fetch_fundamentals(ticker: str) -> dict:
    """Fetch a snapshot of key fundamental metrics for a ticker."""
    info = yf.Ticker(ticker).info
    return {
        "ticker": ticker,
        "pe_ratio": info.get("trailingPE"),
        "market_cap": info.get("marketCap"),
        "revenue_growth": info.get("revenueGrowth"),
        "debt_to_equity": info.get("debtToEquity"),
        "sector": info.get("sector"),
    }


def fetch_and_save_all(tickers: list = None):
    """Fetch price + fundamentals for all tickers and save to data/raw/."""
    tickers = tickers or DEFAULT_TICKERS
    os.makedirs(RAW_DATA_DIR, exist_ok=True)

    fundamentals_rows = []
    for ticker in tickers:
        print(f"Fetching {ticker}...")
        price_df = fetch_price_history(ticker)
        price_df.to_csv(f"{RAW_DATA_DIR}/{ticker}_prices.csv", index=False)

        fundamentals_rows.append(fetch_fundamentals(ticker))

    fundamentals_df = pd.DataFrame(fundamentals_rows)
    fundamentals_df.to_csv(f"{RAW_DATA_DIR}/fundamentals.csv", index=False)
    print(f"Saved data for {len(tickers)} tickers to {RAW_DATA_DIR}/")


if __name__ == "__main__":
    fetch_and_save_all()
