import backtrader as bt
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import coint

# config

INITIAL_CASH = 20_000_000
COMMISSION = 2.0

LOOKBACK = 90
LONG_ENTRY_Z = -1.1
LONG_EXIT_Z = -0.5
SHORT_ENTRY_Z = 0.9
SHORT_EXIT_Z = 0.5

POSITION_SIZE = 1350

# data loading

def load_csv_data(path, start_date = "", end_date = ""): # Expected columns: date, open, high, low, close, volume

    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df.set_index("date", inplace=True)
    if start_date:
        df = df.loc[start_date:]
    if end_date:
        df = df.loc[:end_date]
    # df.close.fillna(method='ffill', inplace=True)
    datafeed = bt.feeds.PandasData(dataname=df)

    return datafeed

# utilities

def compute_hedge_ratio(y, x): # finds the beta by signle variable linear regression
    # y_na = y.isna()
    # x_na = x.isna()
    # y = y[~(y_na|x_na)]
    # x = x[~(y_na|x_na)]
    beta = np.cov(y, x)[0, 1] / np.var(x)
    return beta

def compute_spread(y, x, beta):
    return y - beta * x

def compute_zscore(series): # Compute z-score of a series.
    return ( series - np.mean(series) ) / np.std(series)


def test_cointegration(y, x):
    # y_na = y.isna()
    # x_na = x.isna()
    # y = y[~(y_na|x_na)]
    # x = x[~(y_na|x_na)]
    score, pvalue, _ = coint(y, x)
    return {
        "test_statistic": score,
        "pvalue": pvalue
    }

# indicators

class SpreadIndicator(bt.Indicator):
    lines = ("spread",)
    params = (("beta", 1.0),)

    def __init__(self):
        self.lines.spread = (self.data0 - self.p.beta * self.data1)


class RollingZScore(bt.Indicator):
    lines = ("zscore", "mean", "std")
    params = (("period", 60),)

    def __init__(self):
        mean = bt.indicators.SimpleMovingAverage(self.data, period=self.p.period)
        std = bt.indicators.StandardDeviation(self.data, period=self.p.period)
        self.lines.mean = mean
        self.lines.std = std
        self.lines.zscore = (self.data - mean) / std

class RollingBeta(bt.Indicator):
    lines = ("beta",)
    params = (("period", 60),)

    def next(self):
        y = np.array(self.data0.get(size=self.p.period))
        x = np.array(self.data1.get(size=self.p.period))
        # y_na = y.isna()
        # x_na = x.isna()
        # y = y[~(y_na|x_na)]
        # x = x[~(y_na|x_na)]
        beta = (np.cov(y, x)[0, 1]/ np.var(x))
        self.lines.beta[0] = beta

# base strategy

class BaseResearchStrategy(bt.Strategy):
    params = (("printlog", True),)

    def log(self, txt):
        if self.p.printlog:
            dt = self.datas[0].datetime.date(0)
            print(f"{dt} | {txt}")

    def notify_order(self, order):
        if order.status in [order.Submitted,order.Accepted]:
            return

        if order.status == order.Completed:
            side = "BUY" if order.isbuy() else "SELL" 

            self.log(
                f"{side} EXECUTED | Price={order.executed.price:.2f} | Size={order.executed.size}")

        elif order.status in [order.Canceled, order.Margin, order.Rejected]:
            self.log("ORDER FAILED")

# future pairs strategy

class FuturesPairsStrategy(BaseResearchStrategy):
    params = (
        ("lookback", LOOKBACK),
        ("long_entry_z", LONG_ENTRY_Z),
        ("long_exit_z", LONG_EXIT_Z),
        ("short_entry_z", SHORT_ENTRY_Z),
        ("short_exit_z", SHORT_EXIT_Z),
        ("size", POSITION_SIZE),
        ("dynamic_beta", True),
    )

    def __init__(self):

        if self.p.dynamic_beta:
            self.beta = RollingBeta(self.data0.close, self.data1.close, period=self.p.lookback)
        else:
            self.beta = 1.0

        self.spread = (self.data0.close - self.beta * self.data1.close)
        # SpreadIndicator(self.data0.close, self.data1.close, beta=self.beta)

        self.zscore = RollingZScore( self.spread, period=self.p.lookback )

    def next(self):
        z = self.zscore.zscore[0]
        pos0 = self.getposition(self.data0).size

        if (z > self.p.short_entry_z) and (pos0 == 0):
            self.sell( self.data0, size=self.p.size )

            self.buy( self.data1, size=self.beta * self.p.size )

            self.log( f"SHORT SPREAD | z={z:.2f}" )

        elif (z < self.p.long_entry_z) and (pos0 == 0):
            self.buy(self.data0, size=self.p.size)

            self.sell(self.data1, size=self.beta * self.p.size)

            self.log(f"LONG SPREAD | z={z:.2f}")

        elif (((z < self.p.short_exit_z) and (pos0 < 0)) or ((z > self.p.long_exit_z) and (pos0 > 0))):

            self.close(self.data0)
            self.close(self.data1)
            self.log(f"EXIT SPREAD | z={z:.2f}")


# ELECDMBL from spot strategy

class ElectricityBasisStrategy(BaseResearchStrategy): # data0 electricity future, data1 theo price (derived from spot)
 
    params = (
        ("lookback", LOOKBACK),
        ("long_entry_z", LONG_ENTRY_Z),
        ("long_exit_z", LONG_EXIT_Z),
        ("short_entry_z", SHORT_ENTRY_Z),
        ("short_exit_z", SHORT_EXIT_Z),
        ("size", POSITION_SIZE),
    )

    def __init__(self):
        self.basis = (self.data0.close - self.data1.close)

        self.zscore = RollingZScore(self.basis, period=self.p.lookback)

    def next(self):
        z = self.zscore.zscore[0]
        if not pd.isna(z):

            position = self.getposition(self.data0).size

            if (z > self.p.short_entry_z) and (position == 0):
                self.sell(self.data0, size=self.p.size)

                self.log(f"SHORT FUTURE | z={z:.2f}")

            elif (z < self.p.long_entry_z) and (position == 0):
                self.buy(self.data0, size=self.p.size)
                self.log(f"LONG FUTURE | z={z:.2f}")

            elif ((z < self.p.short_exit_z) and (position < 0)) or ((z > self.p.long_entry_z) and (position > 0)):
            # elif(abs(z)<0.05) and (position!=0):
                self.close(self.data0)
                self.log(f"EXIT POSITION | z={z:.2f}")

# commissions
class FuturesCommission(bt.CommInfoBase):
    params = (
        ("commission", COMMISSION),
        ("mult", 1.0),
        ("margin", 0.1),
        ("stocklike", False),
        ("commtype", bt.CommInfoBase.COMM_FIXED),
    )
# analytics

def pretty_print_trade_analysis(analyzer):
    total_open = analyzer.total.open
    total_closed = analyzer.total.closed
    total_won = analyzer.won.total
    total_lost = analyzer.lost.total

    win_rate = (
        total_won / total_closed * 100
        if total_closed > 0 else 0
    )

    gross_pnl = analyzer.pnl.gross.total
    net_pnl = analyzer.pnl.net.total

    avg_win = analyzer.won.pnl.average
    avg_loss = analyzer.lost.pnl.average

    max_win = analyzer.won.pnl.max
    max_loss = analyzer.lost.pnl.max

    avg_trade_len = analyzer.len.average
    max_trade_len = analyzer.len.max

    print("\n" + "=" * 45)
    print("            TRADE ANALYSIS REPORT")
    print("=" * 45)

    print("\n--- Trade Summary ---")

    print(f"{'Total Trades:':30s} {total_closed}")
    print(f"{'Open Trades:':30s} {total_open}")
    print(f"{'Winning Trades:':30s} {total_won}")
    print(f"{'Losing Trades:':30s} {total_lost}")
    print(f"{'Win Rate (%):':30s} {win_rate:.2f}")

    print("\n--- Profit & Loss ---")

    print(f"{'Gross PnL:':30s} {gross_pnl:,.2f}")
    print(f"{'Net PnL:':30s} {net_pnl:,.2f}")
    print(f"{'Average Winning Trade:':30s} {avg_win:,.2f}")
    print(f"{'Average Losing Trade:':30s} {avg_loss:,.2f}")
    print(f"{'Max Winning Trade:':30s} {max_win:,.2f}")
    print(f"{'Max Losing Trade:':30s} {max_loss:,.2f}")

    print("\n--- Streaks ---")

    print(
        f"{'Longest Winning Streak:':30s} "
        f"{analyzer.streak.won.longest}"
    )

    print(
        f"{'Longest Losing Streak:':30s} "
        f"{analyzer.streak.lost.longest}"
    )

    print("\n--- Trade Duration ---")

    print(f"{'Average Bars Held:':30s} {avg_trade_len:.2f}")
    print(f"{'Maximum Bars Held:':30s} {max_trade_len}")

    print("\n--- Long Trades ---")

    print(f"{'Total Long Trades:':30s} {analyzer.long.total}")
    print(f"{'Long Wins:':30s} {analyzer.long.won}")
    print(f"{'Long Losses:':30s} {analyzer.long.lost}")
    print(
        f"{'Long Net PnL:':30s} "
        f"{analyzer.long.pnl.total:,.2f}"
    )

    print("\n--- Short Trades ---")

    print(f"{'Total Short Trades:':30s} {analyzer.short.total}")
    print(f"{'Short Wins:':30s} {analyzer.short.won}")
    print(f"{'Short Losses:':30s} {analyzer.short.lost}")
    print(
        f"{'Short Net PnL:':30s} "
        f"{analyzer.short.pnl.total:,.2f}"
    )

    print("\n" + "=" * 45)

def print_strategy_analytics(strategy):
    
    print("\n==============================")
    print("BACKTEST ANALYTICS")
    print("==============================")

    print("\nSharpe Ratio:")
    print(strategy.analyzers.sharpe.get_analysis()['sharperatio'])

    print("\nDrawdown:")
    print(strategy.analyzers.drawdown.get_analysis()['max']['drawdown'], "%")
    print(strategy.analyzers.drawdown.get_analysis()['max']['moneydown'])

    print("\nReturns:")
    print(100*strategy.analyzers.returns.get_analysis()['rtot'], "%")

    print("\nTrade Analysis:")
    pretty_print_trade_analysis(strategy.analyzers.trades.get_analysis())


# Backtest Engine


def create_cerebro(strategy_class, initial_cash=INITIAL_CASH, commission=COMMISSION):

    cerebro = bt.Cerebro()

    cerebro.addstrategy(strategy_class)

    cerebro.broker.setcash(initial_cash)
    comminfo = FuturesCommission(commission = commission)
    cerebro.broker.addcommissioninfo(comminfo)

    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe")

    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")

    cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")

    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")

    return cerebro


def run_backtest(
    strategy_class,
    datafeeds,
    initial_cash=INITIAL_CASH,
    commission=COMMISSION,
    plot=True
):
    cerebro = create_cerebro(
        strategy_class,
        initial_cash,
        commission
    )

    for data in datafeeds:
        cerebro.adddata(data)

    print("Starting Portfolio Value:", cerebro.broker.getvalue())

    results = cerebro.run()

    strategy = results[0]

    print("Final Portfolio Value:", cerebro.broker.getvalue())
    try:
        print_strategy_analytics(strategy)
        if plot:
            cerebro.plot()
            plt.savefig("final/cerebro1.png")
    except Exception as e:
        print(e)

    return strategy

# run backtest

def run_futures_pairs_example(x = "data/CRUDEOIL_0_till_10mar.csv", y = "data/CRUDEOIL_0_till_10mar.csv", 
                              start_date = "2024-01-01", end_date = "2026-02-28", plot = False):
    future_x = load_csv_data(x, start_date, end_date)

    future_y = load_csv_data(y, start_date, end_date)

    run_backtest(strategy_class=FuturesPairsStrategy, datafeeds=[future_x, future_y],
        initial_cash=INITIAL_CASH, commission=COMMISSION, plot=plot)

def run_electricity_basis_example(start_date = "2024-01-01", end_date = "2026-02-28", plot = True):

    electricity_future = load_csv_data("data/ELECDMBL_0_till_10mar.csv", start_date, end_date)
    theoretical_price = load_csv_data("data/theo.csv", start_date, end_date)

    run_backtest(
        strategy_class=ElectricityBasisStrategy,
        datafeeds=[
            electricity_future,
            theoretical_price
        ],
        initial_cash=INITIAL_CASH,
        commission=COMMISSION, 
        plot=plot
    )


def visualize_spread(y, x):

    beta = compute_hedge_ratio(y, x)
    spread = compute_spread(y, x, beta)
    z = compute_zscore(spread)
    fig, ax = plt.subplots(
        2,
        1,
        figsize=(12, 8)
    )

    ax[0].plot(spread)
    ax[0].set_title("Spread")

    ax[1].plot(z)
    ax[1].axhline(SHORT_ENTRY_Z, linestyle="--")
    ax[1].axhline(SHORT_EXIT_Z, linestyle="--")
    ax[1].axhline(LONG_ENTRY_Z, linestyle="--")
    ax[1].axhline(LONG_EXIT_Z, linestyle="--")
    ax[1].set_title("Z-Score")

    plt.tight_layout()
    plt.savefig("final/spread1.png")
    plt.show()

if __name__ == "__main__":

    x = "data/theo.csv"
    start_date = "2025-08-01"
    end_date = "2026-01-30"
    visualize_spread(
        pd.read_csv(x, index_col=0, parse_dates=True).loc[start_date:end_date].close,
        pd.read_csv(x, index_col=0, parse_dates=True).loc[start_date:end_date].close_elecdmbl
    )
    run_electricity_basis_example(start_date, end_date, True)

    # x = "data/CRUDEOIL_1_till_10mar.csv"
    # y = "data/NATGAS_1_till_10mar.csv"
    # start_date = "2024-01-01"
    # end_date = "2025-12-31"
    # visualize_spread(
    #     y=pd.read_csv(x, index_col=0, parse_dates=True).loc[start_date:end_date].close,
    #     x=pd.read_csv(y, index_col=0, parse_dates=True).loc[start_date:end_date].close
    # )
    # run_futures_pairs_example(x,y,start_date,end_date,plot=True)