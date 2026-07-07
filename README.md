# Stock predictor

A learning project that combines technical indicators, fundamentals, and
news sentiment to generate directional stock recommendations — with honest
backtesting to check whether the signal is actually useful.

**Important**: this predicts relative direction (does the stock likely
outperform a benchmark over the next few days), not exact prices. Treat
outputs as one input into your own decisions, not financial advice.

## Folder structure

```
stock-predictor/
├── config/
│   └── settings.py          # tickers, API keys, model settings
├── data/
│   ├── raw/                 # raw price/fundamentals CSVs (gitignored)
│   └── processed/           # feature-engineered datasets (gitignored)
├── notebooks/                # exploratory analysis, scratch work
├── src/
│   ├── data_ingestion/
│   │   ├── price_data.py    # yfinance price + fundamentals pull
│   │   └── news_data.py     # NewsAPI headline pull
│   ├── features/
│   │   ├── technical_indicators.py  # RSI, MACD, SMA, Bollinger Bands
│   │   └── sentiment.py             # FinBERT sentiment scoring
│   ├── models/
│   │   └── train_model.py   # XGBoost training + chronological split
│   ├── backtesting/
│   │   └── backtest.py      # backtesting.py strategy + stats
│   └── dashboard/
│       └── app.py           # Streamlit dashboard
├── tests/
├── requirements.txt
└── README.md
```

## Setup

1. Create a virtual environment and install dependencies:
   ```
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. Create a `.env` file in the project root for API keys (optional for the
   price-only path, required for news sentiment):
   ```
   NEWSAPI_KEY=your_key_here
   ALPHA_VANTAGE_KEY=your_key_here
   ```

3. Fetch some data:
   ```
   python src/data_ingestion/price_data.py
   ```

4. Launch the dashboard:
   ```
   streamlit run src/dashboard/app.py
   ```

## Suggested build order

1. Get `price_data.py` pulling and `app.py` charting — confirms the pipeline works end to end.
2. Add `technical_indicators.py` output to the dashboard.
3. Wire up `news_data.py` + `sentiment.py` for a sentiment score per ticker.
4. Build labels and train a model in `train_model.py` (chronological split — never random).
5. Run `backtest.py` against the model's predictions and compare to a simple SMA-crossover baseline.
6. Only once backtesting shows a real edge, surface the model's signal in the dashboard.

## Notes

- `data/raw` and `data/processed` are for local caching — don't commit large CSVs.
- Never use a random train/test split on time series data — it leaks future
  information and will make your model look better than it is.
- Backtest against a simple baseline (e.g. buy-and-hold or SMA crossover)
  so you know if the ML model is actually adding value.
