"""
Central configuration for the stock predictor project.
Keep API keys in a .env file (never commit that file) and load them here.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --- Tickers to track ---
# Indian (NSE) large caps. yfinance uses the ".NS" suffix for NSE, ".BO" for BSE.
DEFAULT_TICKERS = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS"]

# --- Indices to show live on the dashboard (yfinance symbols) ---
INDEX_TICKERS = {
    "Nifty 50": "^NSEI",
    "Sensex": "^BSESN",
    "Bank Nifty": "^NSEBANK",
}

# --- Screener universe ---
# A static snapshot of NSE large caps (roughly the Nifty 50). This is the pool
# the "most traded" and "recommended" modules rank within — it is NOT the whole
# market, and index membership drifts over time, so treat it as a starting list.
NIFTY50_UNIVERSE = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "BAJFINANCE.NS", "ASIANPAINT.NS", "MARUTI.NS",
    "HCLTECH.NS", "SUNPHARMA.NS", "TITAN.NS", "ULTRACEMCO.NS", "WIPRO.NS",
    "NESTLEIND.NS", "ONGC.NS", "NTPC.NS", "POWERGRID.NS", "M&M.NS",
    "TATAMOTORS.NS", "TATASTEEL.NS", "JSWSTEEL.NS", "ADANIENT.NS", "ADANIPORTS.NS",
    "COALINDIA.NS", "BAJAJFINSV.NS", "GRASIM.NS", "HDFCLIFE.NS", "SBILIFE.NS",
    "BRITANNIA.NS", "DRREDDY.NS", "CIPLA.NS", "DIVISLAB.NS", "EICHERMOT.NS",
    "HEROMOTOCO.NS", "HINDALCO.NS", "INDUSINDBK.NS", "TECHM.NS", "BPCL.NS",
    "TATACONSUM.NS", "APOLLOHOSP.NS", "BAJAJ-AUTO.NS", "UPL.NS", "LTIM.NS",
]

# --- Date ranges ---
HISTORY_YEARS = 5  # how many years of price history to pull

# --- API keys (set these in a .env file at project root) ---
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY", "")
ALPHA_VANTAGE_KEY = os.getenv("ALPHA_VANTAGE_KEY", "")

# --- Paths ---
RAW_DATA_DIR = "data/raw"
PROCESSED_DATA_DIR = "data/processed"

# --- Model settings ---
PREDICTION_HORIZON_DAYS = 5  # predict performance N trading days ahead
BENCHMARK_TICKER = "^NSEI"   # Nifty 50, used as the relative-performance baseline
TRAIN_TEST_SPLIT_DATE = "2024-01-01"  # chronological split, never random
