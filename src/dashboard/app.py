"""
Streamlit dashboard for the Indian (NSE) stock predictor.

Top strip: live-ish index levels (Nifty 50 / Sensex / Bank Nifty).
Tab 1 — Market screener: most-traded stocks + a transparent multi-factor
        "recommended" ranking.
Tab 2 — Ticker analysis: candlestick + technical indicators for one stock.

Data is from yfinance and is DELAYED (~15 min), not an exchange feed. Nothing
here is investment advice — the screener is a starting point for your own research.

Run with: streamlit run src/dashboard/app.py
"""

import sys
import os

import streamlit as st
import plotly.graph_objects as go

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.data_ingestion.price_data import fetch_price_history
from src.data_ingestion.market_data import (
    resolve_ticker, get_index_quotes, get_most_traded, build_screener,
    get_stock_detail, get_news, get_chart_history,
    get_financials, get_shareholding, generate_pros_cons,
)
from src.features.technical_indicators import add_technical_indicators, technical_signal

st.set_page_config(page_title="Stock Predictor", layout="wide")


# --------------------------------------------------------------------------- #
# Cached data access (keeps the UI responsive; refreshes on the given TTL)
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=300)
def cached_indices():
    return get_index_quotes()


@st.cache_data(ttl=300)
def cached_most_traded():
    return get_most_traded(top_n=10)


@st.cache_data(ttl=3600)
def cached_screener():
    return build_screener(top_n=15)


@st.cache_data(ttl=900)
def cached_resolve(q):
    return resolve_ticker(q)


@st.cache_data(ttl=900)
def cached_prices(symbol):
    return fetch_price_history(symbol)


@st.cache_data(ttl=900)
def cached_detail(symbol):
    return get_stock_detail(symbol)


@st.cache_data(ttl=900)
def cached_news(symbol):
    return get_news(symbol, n=8)


@st.cache_data(ttl=900)
def cached_chart(symbol, period, interval):
    return get_chart_history(symbol, period, interval)


@st.cache_data(ttl=3600)
def cached_financials(symbol):
    return get_financials(symbol)


@st.cache_data(ttl=3600)
def cached_shareholding(symbol):
    return get_shareholding(symbol)


def _fmt_market_cap(mc):
    if not mc:
        return "—"
    if mc >= 1e12:
        return f"₹{mc / 1e12:.2f} L Cr"   # lakh crore
    return f"₹{mc / 1e7:,.0f} Cr"


# --------------------------------------------------------------------------- #
# Top: index strip
# --------------------------------------------------------------------------- #
st.title("📈 Indian market dashboard")

try:
    indices = cached_indices()
    cols = st.columns(len(indices))
    for col, idx in zip(cols, indices):
        if idx["price"] is None:
            col.metric(idx["name"], "—")
        else:
            col.metric(idx["name"], f"{idx['price']:,.1f}", f"{idx['change_pct']:+.2f}%")
except Exception as e:
    st.warning(f"Could not load index levels right now ({e}).")

st.caption("Prices via Yahoo Finance — delayed ~15 min. Not investment advice.")

screener_tab, ticker_tab = st.tabs(["📊 Market screener", "🔎 Ticker analysis"])


# --------------------------------------------------------------------------- #
# Tab 1: screener
# --------------------------------------------------------------------------- #
with screener_tab:
    left, right = st.columns(2)

    with left:
        st.subheader("Most traded today")
        st.caption("Ranked by traded value (price × volume) within the NSE large-cap universe.")
        with st.spinner("Loading turnover…"):
            mt = cached_most_traded()
        st.dataframe(
            mt,
            hide_index=True,
            use_container_width=True,
            column_config={
                "ticker": "Ticker",
                "last_price": st.column_config.NumberColumn("Last price", format="₹%.2f"),
                "turnover_cr": st.column_config.NumberColumn("Turnover (₹ cr)", format="%.0f"),
            },
        )

    with right:
        st.subheader("Screener — highest composite score")
        st.caption(
            "A transparent blend of valuation, quality, leverage, growth, momentum "
            "and analyst view — each rank-normalised across the universe. A screen "
            "to investigate, **not** a buy signal."
        )
        with st.spinner("Scoring the universe (first load is slow, then cached)…"):
            scr = cached_screener()

        show = scr[["ticker", "score", "pe", "roe", "rev_growth", "mom_3m", "rec_key"]].copy()
        for c in ["roe", "rev_growth", "mom_3m"]:  # fractions -> percent for display
            show[c] = show[c] * 100
        st.dataframe(
            show,
            hide_index=True,
            use_container_width=True,
            column_config={
                "ticker": "Ticker",
                "score": st.column_config.ProgressColumn(
                    "Score", min_value=0, max_value=100, format="%.0f"),
                "pe": st.column_config.NumberColumn("P/E", format="%.1f"),
                "roe": st.column_config.NumberColumn("ROE", format="%.1f%%"),
                "rev_growth": st.column_config.NumberColumn("Rev growth", format="%.1f%%"),
                "mom_3m": st.column_config.NumberColumn("3m return", format="%.1f%%"),
                "rec_key": "Analysts",
            },
        )
        with st.expander("How is the score built?"):
            st.markdown(
                "- **Valuation (P/E, 20%)** — lower is better; loss-making stocks excluded.\n"
                "- **Quality (ROE, 15%)** — higher return on equity is better.\n"
                "- **Leverage (D/E, 10%)** — lower debt is better.\n"
                "- **Growth (revenue, 15%)** — higher is better.\n"
                "- **Momentum (3-month return, 15%)** — higher is better.\n"
                "- **Analyst view (15%)** — consensus rating (strong-buy…strong-sell).\n"
                "- **Target upside (10%)** — analyst mean target vs current price.\n\n"
                "Each factor is a percentile rank within the universe, so the score is "
                "*relative* to these peers. Low P/E alone is not a buy — cheap stocks are "
                "often cheap for a reason (value traps). Always read the sub-factors."
            )


# --------------------------------------------------------------------------- #
# Tab 2: single-ticker analysis
# --------------------------------------------------------------------------- #
with ticker_tab:
    query = st.text_input(
        "Search a stock (symbol or company name)",
        value="RELIANCE",
        help="Type 'VEDL', 'vedanta', or 'RELIANCE.NS' — it resolves to an NSE symbol.",
    )

    if query:
        with st.spinner(f"Resolving '{query}'…"):
            symbol, name = cached_resolve(query)

        if not symbol:
            st.error(f"Couldn't find a stock matching '{query}'. Try the NSE symbol, e.g. `VEDL`.")
            st.stop()

        with st.spinner(f"Loading {symbol}…"):
            detail = cached_detail(symbol)
            price_df = cached_prices(symbol)   # 5y daily — drives signals & indicators

        if price_df.empty:
            st.error(f"No price history for '{symbol}'.")
            st.stop()

        enriched_df = add_technical_indicators(price_df)
        sig = technical_signal(enriched_df)

        # --- Header ---
        st.subheader(f"{detail.get('name') or name}  ·  `{symbol}`")
        subtitle = " · ".join(x for x in [detail.get("sector"), detail.get("industry")] if x)
        if subtitle:
            st.caption(subtitle)

        # --- Signal cards ---
        price = detail.get("price") or float(enriched_df.iloc[-1]["Close"])
        chg = detail.get("change_pct")
        target = detail.get("target")
        upside = (target / price - 1) * 100 if (target and price) else None
        emoji = {"Bullish": "🟢", "Neutral": "🟡", "Bearish": "🔴"}[sig["label"]]
        rec = (detail.get("rec_key") or "—").replace("_", " ").title()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Price", f"₹{price:,.2f}", f"{chg:+.2f}%" if chg is not None else None)
        c2.metric("Technical signal", f"{emoji} {sig['label']}",
                  f"score {sig['score']:+d}", delta_color="off")
        c3.metric("Analyst consensus", rec,
                  f"{detail['n_analysts']} analysts" if detail.get("n_analysts") else None,
                  delta_color="off")
        c4.metric("Mean target", f"₹{target:,.0f}" if target else "—",
                  f"{upside:+.1f}% upside" if upside is not None else None)

        with st.expander("Why this technical signal?"):
            st.markdown("\n".join(f"- {r}" for r in sig["reasons"]))
            st.caption(
                "Rules-based read of RSI, moving averages and MACD — combined with the "
                "analyst consensus above. This is **not** the ML model (Phases 4–6) and "
                "**not** investment advice."
            )

        # --- Chart with range selector ---
        period_map = {
            "5D": ("5d", "30m"), "1M": ("1mo", "1d"), "3M": ("3mo", "1d"),
            "6M": ("6mo", "1d"), "1Y": ("1y", "1d"), "5Y": ("5y", "1d"),
        }
        choice = st.radio("Range", list(period_map), index=0, horizontal=True,
                          label_visibility="collapsed")
        period, interval = period_map[choice]
        with st.spinner(f"Loading {choice} chart…"):
            chart_df = cached_chart(symbol, period, interval)

        if chart_df.empty:
            st.warning(f"No {choice} data for {symbol}.")
        else:
            fig = go.Figure()
            fig.add_trace(go.Candlestick(
                x=chart_df["Date"], open=chart_df["Open"], high=chart_df["High"],
                low=chart_df["Low"], close=chart_df["Close"], name=symbol,
            ))
            if interval == "1d" and len(chart_df) >= 20:  # SMAs only meaningful on daily bars
                ind = add_technical_indicators(chart_df)
                fig.add_trace(go.Scatter(x=ind["Date"], y=ind["sma_20"], name="SMA 20"))
                fig.add_trace(go.Scatter(x=ind["Date"], y=ind["sma_50"], name="SMA 50"))
            # Hide non-trading periods (weekends, and off-hours on the intraday
            # view) so bars sit flush instead of stretching the axis with blank
            # gaps that make the range look wider than it is.
            rangebreaks = [dict(bounds=["sat", "mon"])]
            if interval != "1d":
                rangebreaks.append(dict(bounds=[15.5, 9.25], pattern="hour"))
            fig.update_xaxes(rangebreaks=rangebreaks)
            fig.update_layout(height=460, xaxis_rangeslider_visible=False,
                              margin=dict(l=0, r=0, t=10, b=0),
                              legend=dict(orientation="h", y=1.02, x=0))
            st.plotly_chart(fig, use_container_width=True)

        # --- Pros & Cons (screener.in-style heuristics) ---
        pros, cons = generate_pros_cons(detail)
        pc1, pc2 = st.columns(2)
        with pc1:
            st.markdown("**✅ Pros**")
            st.markdown("\n".join(f"- {p}" for p in pros) if pros else "- —")
        with pc2:
            st.markdown("**⚠️ Cons**")
            st.markdown("\n".join(f"- {c}" for c in cons) if cons else "- —")
        st.caption("Rule-of-thumb flags from the ratios below — not a full analysis.")

        # --- Key ratios grid ---
        st.markdown("**Key ratios**")
        latest = enriched_df.iloc[-1]
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Market cap", _fmt_market_cap(detail.get("market_cap")))
        s1.metric("P/E", f"{detail['pe']:.1f}" if detail.get("pe") else "—")
        s1.metric("P/B", f"{detail['pb']:.2f}" if detail.get("pb") else "—")
        s2.metric("Book value", f"₹{detail['book_value']:,.0f}" if detail.get("book_value") else "—")
        s2.metric("EPS (TTM)", f"₹{detail['eps']:,.2f}" if detail.get("eps") else "—")
        s2.metric("Div yield", f"{detail['div_yield']:.2f}%" if detail.get("div_yield") else "—")
        s3.metric("ROE", f"{detail['roe'] * 100:.1f}%" if detail.get("roe") is not None else "—")
        s3.metric("ROA", f"{detail['roa'] * 100:.1f}%" if detail.get("roa") is not None else "—")
        s3.metric("Debt/Equity", f"{detail['dte']:.1f}%" if detail.get("dte") is not None else "—")
        s4.metric("52-wk high", f"₹{detail['week52_high']:,.0f}" if detail.get("week52_high") else "—")
        s4.metric("52-wk low", f"₹{detail['week52_low']:,.0f}" if detail.get("week52_low") else "—")
        s4.metric("RSI (14)", f"{latest['rsi_14']:.1f}" if latest.get("rsi_14") == latest.get("rsi_14") else "—")

        # --- Financials (screener.in-style) ---
        with st.spinner("Loading financials…"):
            fin = cached_financials(symbol)

        if not fin["quarterly"].empty:
            st.markdown("**Quarterly results** — ₹ crore")
            st.dataframe(fin["quarterly"], use_container_width=True)

        ftabs = st.tabs(["Profit & Loss", "Balance sheet", "Cash flow", "Shareholding"])
        with ftabs[0]:
            if fin["annual"].empty:
                st.caption("Annual P&L not available.")
            else:
                st.caption("Annual, ₹ crore")
                st.dataframe(fin["annual"], use_container_width=True)
        with ftabs[1]:
            if fin["balance_sheet"].empty:
                st.caption("Balance sheet not available.")
            else:
                st.caption("₹ crore")
                st.dataframe(fin["balance_sheet"], use_container_width=True)
        with ftabs[2]:
            if fin["cash_flow"].empty:
                st.caption("Cash flow not available.")
            else:
                st.caption("₹ crore")
                st.dataframe(fin["cash_flow"], use_container_width=True)
        with ftabs[3]:
            sh = cached_shareholding(symbol)
            if not sh:
                st.caption("Shareholding data not available.")
            else:
                sc = st.columns(len(sh))
                for c, (k, v) in zip(sc, sh.items()):
                    c.metric(k, f"{v:.1f}%")
                st.caption(
                    "Approximate — yfinance exposes insiders (≈ promoters) and "
                    "institutions only, not the exact NSE promoter/FII/DII split."
                )

        # --- News ---
        st.markdown("**Recent news**")
        news = cached_news(symbol)
        if not news:
            st.caption("No recent headlines found for this stock.")
        for item in news:
            date = (item["published"] or "")[:10]
            title = item["title"]
            line = f"[{title}]({item['link']})" if item.get("link") else title
            st.markdown(f"- {line}  \n  <sub>{item['publisher']} · {date}</sub>",
                        unsafe_allow_html=True)

        st.info(
            "The **ML model** buy/sell recommendation (trained + backtested) lands in "
            "Phases 4–6 and will appear alongside these rules-based signals."
        )
