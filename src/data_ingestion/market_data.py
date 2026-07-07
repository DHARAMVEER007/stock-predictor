"""
Market-wide data helpers for the dashboard, all built on free yfinance data:

  - resolve_ticker(): turn user input ("VEDL", "vedanta") into a real symbol
  - get_index_quotes(): last price + % change for Nifty 50 / Sensex / Bank Nifty
  - get_most_traded(): rank a universe by traded value (turnover)
  - build_screener(): a transparent multi-factor score over the universe

NOTE ON "REAL TIME": yfinance quotes are delayed (typically ~15 min) and pulled
from Yahoo, not the exchange feed. Good enough for a research dashboard; do NOT
treat these numbers as live execution prices.
"""

import sys
import os
import warnings

import pandas as pd
import yfinance as yf

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from config.settings import INDEX_TICKERS, NIFTY50_UNIVERSE

warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------- #
# Ticker resolution
# --------------------------------------------------------------------------- #
def _has_history(symbol: str) -> bool:
    try:
        return not yf.Ticker(symbol).history(period="5d").empty
    except Exception:
        return False


def resolve_ticker(user_input: str):
    """
    Resolve free-form user input to a real yfinance symbol, preferring NSE.

    Handles:
      - exact symbols already valid ("RELIANCE.NS")
      - bare NSE symbols missing the suffix ("VEDL" -> "VEDL.NS")
      - company names ("vedanta" -> "VEDL.NS") via Yahoo search

    Returns (symbol, display_name) or (None, None) if nothing matches.
    """
    q = (user_input or "").strip()
    if not q:
        return None, None

    # 1) Already a fully-qualified, valid symbol.
    if "." in q and _has_history(q):
        return q, q

    # 2) Bare symbol — try NSE then BSE.
    if "." not in q:
        for suffix in (".NS", ".BO"):
            candidate = q.upper() + suffix
            if _has_history(candidate):
                return candidate, candidate

    # 3) Fall back to Yahoo search (handles company names), preferring NSE.
    try:
        quotes = yf.Search(q, max_results=8).quotes or []
    except Exception:
        quotes = []

    def pick(pred):
        for r in quotes:
            sym = r.get("symbol", "")
            if pred(sym):
                return sym, r.get("shortname") or sym
        return None

    return (pick(lambda s: s.endswith(".NS"))
            or pick(lambda s: s.endswith(".BO"))
            or (pick(lambda s: True))
            or (None, None))


# --------------------------------------------------------------------------- #
# Index strip
# --------------------------------------------------------------------------- #
def get_index_quotes() -> list:
    """Last close + % change vs the prior session for each configured index."""
    symbols = list(INDEX_TICKERS.values())
    data = yf.download(symbols, period="5d", interval="1d",
                       progress=False, auto_adjust=True)
    close = data["Close"].dropna(how="all")
    out = []
    for name, sym in INDEX_TICKERS.items():
        series = close[sym].dropna()
        if len(series) < 2:
            out.append({"name": name, "price": None, "change_pct": None})
            continue
        last, prev = series.iloc[-1], series.iloc[-2]
        out.append({
            "name": name,
            "price": float(last),
            "change_pct": float((last / prev - 1) * 100),
        })
    return out


# --------------------------------------------------------------------------- #
# Universe price history (shared by most-traded and momentum)
# --------------------------------------------------------------------------- #
def _universe_prices(universe: list, period: str = "6mo") -> pd.DataFrame:
    """Batch-download Close+Volume for the universe in a single call."""
    return yf.download(universe, period=period, interval="1d",
                       progress=False, auto_adjust=True, group_by="column")


def get_most_traded(universe: list = None, top_n: int = 10) -> pd.DataFrame:
    """
    Rank the universe by most recent-session traded value (close * volume),
    reported in ₹ crore. Turnover is a better "most traded" proxy than raw
    share volume because it is comparable across high- and low-priced stocks.
    """
    universe = universe or NIFTY50_UNIVERSE
    data = _universe_prices(universe, period="1mo")
    close, volume = data["Close"], data["Volume"]
    last_close = close.ffill().iloc[-1]
    last_volume = volume.ffill().iloc[-1]
    turnover_cr = (last_close * last_volume) / 1e7  # 1 crore = 1e7
    df = pd.DataFrame({
        "ticker": turnover_cr.index,
        "last_price": last_close.reindex(turnover_cr.index).values,
        "turnover_cr": turnover_cr.values,
    }).dropna(subset=["turnover_cr"])
    return df.sort_values("turnover_cr", ascending=False).head(top_n).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Multi-factor screener
# --------------------------------------------------------------------------- #
def _fetch_fundamentals(symbol: str) -> dict:
    """One row of point-in-time fundamentals + analyst view for a symbol."""
    try:
        info = yf.Ticker(symbol).info
    except Exception:
        info = {}
    return {
        "ticker": symbol,
        "name": info.get("shortName") or symbol,
        "price": info.get("currentPrice"),
        "pe": info.get("trailingPE"),
        "roe": info.get("returnOnEquity"),
        "dte": info.get("debtToEquity"),
        "rev_growth": info.get("revenueGrowth"),
        "rec_mean": info.get("recommendationMean"),        # 1=strong buy .. 5=strong sell
        "rec_key": info.get("recommendationKey"),
        "target": info.get("targetMeanPrice"),
        "n_analysts": info.get("numberOfAnalystOpinions"),
    }


def build_screener(universe: list = None, top_n: int = 10) -> pd.DataFrame:
    """
    Build a transparent multi-factor score over the universe.

    Each factor is converted to a 0..1 percentile RANK within the universe
    (robust to outliers), oriented so higher = more attractive, then combined
    with fixed weights into a 0..100 composite. Missing factors get a neutral
    0.5 so a stock is not punished for a gap in Yahoo's data.

    This is a SCREEN to decide what to investigate — not buy/sell advice.
    """
    universe = universe or NIFTY50_UNIVERSE

    # Fundamentals + analyst view (per-symbol .info calls).
    fund = pd.DataFrame([_fetch_fundamentals(s) for s in universe]).set_index("ticker")

    # 3-month momentum from one batch price download.
    prices = _universe_prices(universe, period="6mo")["Close"]
    mom = (prices.ffill().iloc[-1] / prices.ffill().iloc[0] - 1)
    fund["mom_3m"] = mom.reindex(fund.index)

    # Analyst target upside.
    fund["upside"] = (fund["target"] / fund["price"] - 1)

    def rank(series, higher_better=True):
        r = series.rank(pct=True)
        return (r if higher_better else 1 - r).fillna(0.5)

    scores = pd.DataFrame(index=fund.index)
    scores["Valuation (P/E)"] = rank(fund["pe"].where(fund["pe"] > 0), higher_better=False)
    scores["Quality (ROE)"] = rank(fund["roe"], higher_better=True)
    scores["Leverage (D/E)"] = rank(fund["dte"], higher_better=False)
    scores["Growth (rev)"] = rank(fund["rev_growth"], higher_better=True)
    scores["Momentum (3m)"] = rank(fund["mom_3m"], higher_better=True)
    scores["Analyst view"] = rank(fund["rec_mean"], higher_better=False)
    scores["Target upside"] = rank(fund["upside"], higher_better=True)

    weights = {
        "Valuation (P/E)": 0.20,
        "Quality (ROE)": 0.15,
        "Leverage (D/E)": 0.10,
        "Growth (rev)": 0.15,
        "Momentum (3m)": 0.15,
        "Analyst view": 0.15,
        "Target upside": 0.10,
    }
    composite = sum(scores[c] * w for c, w in weights.items()) * 100

    out = fund.join(scores)
    out["score"] = composite.round(1)
    out = out.reset_index().sort_values("score", ascending=False).head(top_n).reset_index(drop=True)
    return out


# --------------------------------------------------------------------------- #
# Single-stock detail + news (for the Ticker analysis tab)
# --------------------------------------------------------------------------- #
def get_stock_detail(symbol: str) -> dict:
    """Key stats + analyst consensus for one stock (all from yfinance .info)."""
    try:
        info = yf.Ticker(symbol).info
    except Exception:
        info = {}
    price = info.get("currentPrice") or info.get("regularMarketPrice")
    return {
        "name": info.get("longName") or info.get("shortName") or symbol,
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "price": price,
        "prev_close": info.get("previousClose"),
        "change_pct": info.get("regularMarketChangePercent"),
        "market_cap": info.get("marketCap"),
        "week52_high": info.get("fiftyTwoWeekHigh"),
        "week52_low": info.get("fiftyTwoWeekLow"),
        "pe": info.get("trailingPE"),
        "div_yield": info.get("dividendYield"),   # already in percent from yfinance
        "roe": info.get("returnOnEquity"),
        "roa": info.get("returnOnAssets"),
        "dte": info.get("debtToEquity"),
        "book_value": info.get("bookValue"),
        "pb": info.get("priceToBook"),
        "eps": info.get("trailingEps"),
        "op_margin": info.get("operatingMargins"),
        "profit_margin": info.get("profitMargins"),
        "rev_growth": info.get("revenueGrowth"),
        "rec_key": info.get("recommendationKey"),
        "rec_mean": info.get("recommendationMean"),
        "target": info.get("targetMeanPrice"),
        "n_analysts": info.get("numberOfAnalystOpinions"),
    }


def get_news(symbol: str, n: int = 8) -> list:
    """Recent headlines for a symbol (free via yfinance; no NewsAPI key needed)."""
    try:
        raw = yf.Ticker(symbol).news or []
    except Exception:
        raw = []
    items = []
    for a in raw[:n]:
        c = a.get("content", a)  # newer yfinance nests article fields under "content"
        provider = c.get("provider")
        publisher = provider.get("displayName") if isinstance(provider, dict) else c.get("publisher")
        url = c.get("canonicalUrl") or c.get("clickThroughUrl")
        link = url.get("url") if isinstance(url, dict) else c.get("link")
        items.append({
            "title": c.get("title"),
            "publisher": publisher or "—",
            "published": c.get("pubDate") or c.get("providerPublishTime"),
            "link": link,
        })
    return [i for i in items if i["title"]]


def _fmt_statement(df: pd.DataFrame, spec: list, periods: int = 5) -> pd.DataFrame:
    """
    Turn a yfinance statement (metrics as index, period dates as columns) into a
    display table: friendly metric rows × period columns, oldest→newest, values
    pre-formatted as strings (₹ crore, %, or per-share). `spec` is a list of
    (label, yfinance_row, kind) where kind ∈ {cr, pct_of_rev, eps, num}.
    """
    if df is None or df.empty:
        return pd.DataFrame()
    cols = list(df.columns)[:periods][::-1]  # newest-first -> oldest-first
    rev = df.loc["Total Revenue"] if "Total Revenue" in df.index else None
    data = {}
    for label, row, kind in spec:
        series = df.loc[row] if row in df.index else None
        vals = []
        for c in cols:
            v = None if series is None else series.get(c)
            if v is None or pd.isna(v):
                vals.append("—")
            elif kind == "cr":
                vals.append(f"{v / 1e7:,.0f}")
            elif kind == "eps":
                vals.append(f"{v:,.2f}")
            elif kind == "pct_of_rev":
                r = None if rev is None else rev.get(c)
                vals.append(f"{v / r * 100:.1f}%" if r else "—")
            else:
                vals.append(f"{v:,.0f}")
        data[label] = vals
    period_labels = [pd.Timestamp(c).strftime("%b %y") for c in cols]
    result = pd.DataFrame(data, index=period_labels).T
    # Drop period columns with no data at all (yfinance often pads an empty year).
    return result.loc[:, ~(result == "—").all(axis=0)]


def get_financials(symbol: str) -> dict:
    """Quarterly results, annual P&L, balance sheet and cash flow (₹ crore)."""
    t = yf.Ticker(symbol)
    pnl_spec = [
        ("Sales", "Total Revenue", "cr"),
        ("Operating Profit", "Operating Income", "cr"),
        ("OPM %", "Operating Income", "pct_of_rev"),
        ("Net Profit", "Net Income", "cr"),
        ("EPS (₹)", "Diluted EPS", "eps"),
    ]
    bs_spec = [
        ("Total Assets", "Total Assets", "cr"),
        ("Total Debt", "Total Debt", "cr"),
        ("Net Debt", "Net Debt", "cr"),
        ("Equity", "Common Stock Equity", "cr"),
        ("Cash", "Cash And Cash Equivalents", "cr"),
    ]
    cf_spec = [
        ("Operating", "Operating Cash Flow", "cr"),
        ("Investing", "Investing Cash Flow", "cr"),
        ("Financing", "Financing Cash Flow", "cr"),
        ("Free Cash Flow", "Free Cash Flow", "cr"),
    ]
    try:
        return {
            "quarterly": _fmt_statement(t.quarterly_income_stmt, pnl_spec),
            "annual": _fmt_statement(t.income_stmt, pnl_spec),
            "balance_sheet": _fmt_statement(t.balance_sheet, bs_spec),
            "cash_flow": _fmt_statement(t.cashflow, cf_spec),
        }
    except Exception:
        return {"quarterly": pd.DataFrame(), "annual": pd.DataFrame(),
                "balance_sheet": pd.DataFrame(), "cash_flow": pd.DataFrame()}


def get_shareholding(symbol: str) -> dict:
    """
    Rough ownership split from yfinance major holders. NOTE: yfinance only
    exposes insiders (≈ promoters) and institutions — it does NOT give the exact
    NSE promoter/FII/DII breakdown that screener.in shows. "Public" is the
    remainder. Treat as approximate.
    """
    try:
        mh = yf.Ticker(symbol).major_holders
        insiders = float(mh.loc["insidersPercentHeld", "Value"]) * 100
        institutions = float(mh.loc["institutionsPercentHeld", "Value"]) * 100
        public = max(0.0, 100 - insiders - institutions)
        return {"Promoters (insiders)": insiders, "Institutions": institutions,
                "Public & others": public}
    except Exception:
        return {}


def generate_pros_cons(detail: dict) -> tuple:
    """
    Screener.in-style heuristic pros/cons from the fundamentals. These are simple
    rules of thumb, NOT analysis of the full financials — a prompt to dig deeper.
    """
    pros, cons = [], []
    roe, dte, dy = detail.get("roe"), detail.get("dte"), detail.get("div_yield")
    pb, opm, rg = detail.get("pb"), detail.get("op_margin"), detail.get("rev_growth")
    price, target = detail.get("price"), detail.get("target")

    if dte is not None and dte < 30:
        pros.append(f"Low debt (debt/equity {dte:.0f}%).")
    elif dte is not None and dte > 120:
        cons.append(f"High debt (debt/equity {dte:.0f}%).")
    if roe is not None and roe > 0.15:
        pros.append(f"Strong ROE of {roe * 100:.0f}%.")
    elif roe is not None and roe < 0.08:
        cons.append(f"Low ROE of {roe * 100:.0f}%.")
    if dy and dy > 2:
        pros.append(f"Healthy dividend yield of {dy:.1f}%.")
    if opm is not None and opm > 0.18:
        pros.append(f"Healthy operating margin of {opm * 100:.0f}%.")
    if rg is not None and rg > 0.10:
        pros.append(f"Revenue growing ({rg * 100:.0f}% YoY).")
    elif rg is not None and rg < 0:
        cons.append(f"Sales declined ({rg * 100:.0f}% YoY).")
    if price and target and target > price * 1.15:
        cons_or = (target / price - 1) * 100
        pros.append(f"Trades {cons_or:.0f}% below the mean analyst target.")
    if pb is not None and pb > 5:
        cons.append(f"Trading at a high price/book of {pb:.1f}×.")
    if detail.get("pe") is None:
        cons.append("No trailing P/E — company may be loss-making.")
    return pros, cons


def get_chart_history(symbol: str, period: str, interval: str) -> pd.DataFrame:
    """Price history for the chart at a chosen period/interval (own call so the
    chart range is independent of the 5y history used for signals/indicators)."""
    df = yf.Ticker(symbol).history(period=period, interval=interval)
    if not df.empty:
        df = df.reset_index()
        # yfinance names the datetime column "Date" (daily) or "Datetime" (intraday)
        df = df.rename(columns={"Datetime": "Date"})
    return df


if __name__ == "__main__":
    print("Indices:", get_index_quotes())
    print("\nMost traded:\n", get_most_traded(top_n=5))
    print("\nScreener top 5:\n",
          build_screener(top_n=5)[["ticker", "name", "score", "pe", "roe", "rec_key"]])
