"""
Computes technical indicators (RSI, MACD, moving averages, Bollinger Bands)
from raw OHLCV price data.

Implemented in pure pandas on purpose: the older `pandas-ta` release the project
originally pinned (0.3.14b0) has been pulled from PyPI, and the current 0.4.x
betas drag in numpy 2 constraints and a reworked API. These indicators are short
enough to own directly, which removes a fragile, unmaintained dependency.
"""

import pandas as pd


def _rsi(close: pd.Series, length: int = 14) -> pd.Series:
    """Wilder's RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    # Wilder smoothing == EWM with alpha = 1/length
    avg_gain = gain.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds a standard set of technical indicators to a price DataFrame.
    Expects columns: Open, High, Low, Close, Volume.
    """
    df = df.copy()
    close = df["Close"]

    # Momentum
    df["rsi_14"] = _rsi(close, length=14)

    # MACD (12/26/9)
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema_12 - ema_26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # Moving averages
    df["sma_20"] = close.rolling(20).mean()
    df["sma_50"] = close.rolling(50).mean()
    df["ema_20"] = close.ewm(span=20, adjust=False).mean()

    # Bollinger Bands (20, 2 std)
    mid = close.rolling(20).mean()
    std = close.rolling(20).std()
    df["bb_mid"] = mid
    df["bb_upper"] = mid + 2 * std
    df["bb_lower"] = mid - 2 * std

    # Volume / return / volatility
    df["volume_change_pct"] = df["Volume"].pct_change()
    df["daily_return"] = close.pct_change()
    df["volatility_10d"] = df["daily_return"].rolling(10).std()

    return df


def technical_signal(df: pd.DataFrame) -> dict:
    """
    A transparent, rules-based technical read of the latest bar — NOT the ML
    model (that arrives in Phase 4-6) and NOT financial advice. Each rule casts
    a +1 (bullish) / -1 (bearish) vote; the net score maps to a label.
    """
    latest = df.iloc[-1]
    votes, reasons = [], []

    rsi = latest.get("rsi_14")
    if pd.notna(rsi):
        if rsi < 30:
            votes.append(1); reasons.append(f"RSI {rsi:.0f} — oversold (bullish)")
        elif rsi > 70:
            votes.append(-1); reasons.append(f"RSI {rsi:.0f} — overbought (bearish)")
        else:
            reasons.append(f"RSI {rsi:.0f} — neutral")

    close, sma20, sma50 = latest.get("Close"), latest.get("sma_20"), latest.get("sma_50")
    if pd.notna(sma50):
        if close > sma50:
            votes.append(1); reasons.append("Price above 50-day SMA (uptrend)")
        else:
            votes.append(-1); reasons.append("Price below 50-day SMA (downtrend)")
    if pd.notna(sma20) and pd.notna(sma50):
        if sma20 > sma50:
            votes.append(1); reasons.append("20-day SMA above 50-day (bullish trend)")
        else:
            votes.append(-1); reasons.append("20-day SMA below 50-day (bearish trend)")

    macd, macd_sig = latest.get("macd"), latest.get("macd_signal")
    if pd.notna(macd) and pd.notna(macd_sig):
        if macd > macd_sig:
            votes.append(1); reasons.append("MACD above signal line (bullish)")
        else:
            votes.append(-1); reasons.append("MACD below signal line (bearish)")

    score = sum(votes)
    label = "Bullish" if score >= 2 else "Bearish" if score <= -2 else "Neutral"
    return {"label": label, "score": score, "reasons": reasons}


if __name__ == "__main__":
    sample = pd.read_csv("data/raw/RELIANCE.NS_prices.csv")
    enriched = add_technical_indicators(sample)
    print(enriched[["Date", "Close", "rsi_14", "macd", "bb_upper", "volatility_10d"]].tail())
