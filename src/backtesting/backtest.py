"""
Backtests a trading strategy driven by model predictions using the
backtesting.py library. Reports return, Sharpe ratio, and max drawdown.
"""

from backtesting import Backtest, Strategy


class ModelSignalStrategy(Strategy):
    """
    A simple strategy: go long when the model's predicted probability
    of outperformance crosses above a threshold, exit when it drops below.
    `signal` must be precomputed and passed in as a column on the data.
    """
    buy_threshold = 0.6
    sell_threshold = 0.4

    def init(self):
        self.signal = self.I(lambda: self.data.signal)

    def next(self):
        if self.signal[-1] > self.buy_threshold and not self.position:
            self.buy()
        elif self.signal[-1] < self.sell_threshold and self.position:
            self.position.close()


def run_backtest(price_df, signal_series, cash: float = 10_000, commission: float = 0.002):
    """
    price_df: DataFrame with Open, High, Low, Close, Volume, indexed by date.
    signal_series: model's predicted probability of outperformance, aligned to price_df's index.
    """
    df = price_df.copy()
    df["signal"] = signal_series
    bt = Backtest(df, ModelSignalStrategy, cash=cash, commission=commission)
    stats = bt.run()
    print(stats)
    return stats, bt


if __name__ == "__main__":
    print("Pass a price DataFrame and a model signal series to run_backtest(). "
          "See README.md for the full workflow.")
