"""Turn daily prices into one row per (stock, rebalance date) with features and the target.

Every feature uses only data up to that day's close. The target looks 5 trading days ahead:
1 if the stock's return beats SPY's return over those days, else 0.
Rebalance dates are every 5th trading day, so the 5 day targets never overlap.
"""
import numpy as np
import pandas as pd

from config import HORIZON

STOCK_FEATURES = ["mom_5", "mom_21", "mom_63", "mom_126", "mom_252", "mom_12_1", "vol_21", "vol_63",
                  "rsi_14", "dist_ma50", "dist_ma200", "volume_ratio", "drawdown_252", "beta_63"]
MARKET_FEATURES = ["spy_mom_21", "spy_mom_63", "spy_vol_21", "vix", "vix_chg_5", "yield_10y", "yield_chg_21"]
FEATURES = [f"rank_{f}" for f in STOCK_FEATURES] + MARKET_FEATURES


def _rsi(close, n=14):
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, min_periods=n).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, min_periods=n).mean()
    return 100 - 100 / (1 + up / down)


def build_dataset(prices, market):
    market = market.set_index("date").sort_index().dropna(subset=["spy"])
    dates = market.index  # trading calendar = days SPY traded
    close = prices.pivot(index="date", columns="ticker", values="close").reindex(dates)
    volume = prices.pivot(index="date", columns="ticker", values="volume").reindex(dates)
    spy = market["spy"]

    ret = close.pct_change(fill_method=None)
    spy_ret = spy.pct_change()

    f = {}
    for k in [5, 21, 63, 126, 252]:
        f[f"mom_{k}"] = close / close.shift(k) - 1
    f["mom_12_1"] = close.shift(21) / close.shift(252) - 1          # classic 12 month minus 1 month momentum
    f["vol_21"] = ret.rolling(21, min_periods=15).std()
    f["vol_63"] = ret.rolling(63, min_periods=45).std()
    f["rsi_14"] = _rsi(close)
    f["dist_ma50"] = close / close.rolling(50, min_periods=40).mean() - 1
    f["dist_ma200"] = close / close.rolling(200, min_periods=150).mean() - 1
    f["volume_ratio"] = volume.rolling(5).mean() / volume.rolling(63, min_periods=45).mean()
    f["drawdown_252"] = close / close.rolling(252, min_periods=150).max() - 1
    cov = (ret.mul(spy_ret, axis=0)).rolling(63, min_periods=45).mean() - \
        ret.rolling(63, min_periods=45).mean().mul(spy_ret.rolling(63, min_periods=45).mean(), axis=0)
    f["beta_63"] = cov.div(spy_ret.rolling(63, min_periods=45).var(ddof=0), axis=0)

    fwd = close.shift(-HORIZON) / close - 1
    spy_fwd = spy.shift(-HORIZON) / spy - 1

    m = pd.DataFrame(index=dates)
    m["spy_mom_21"] = spy / spy.shift(21) - 1
    m["spy_mom_63"] = spy / spy.shift(63) - 1
    m["spy_vol_21"] = spy_ret.rolling(21).std()
    m["vix"] = market["vix"].ffill()
    m["vix_chg_5"] = m["vix"] / m["vix"].shift(5) - 1
    m["yield_10y"] = market["tnx"].ffill()     # ^TNX is quoted in percent
    m["yield_chg_21"] = m["yield_10y"] - m["yield_10y"].shift(21)
    m["spy_fwd_5"] = spy_fwd

    reb = dates[::HORIZON]   # every 5th trading day
    cols = {}
    for name, mat in f.items():
        # cross-sectional percentile rank: where does this stock stand vs all others that day
        cols[f"rank_{name}"] = mat.loc[reb].rank(axis=1, pct=True).stack()
    cols["fwd_5"] = fwd.loc[reb].stack()
    df = pd.DataFrame(cols)
    df.index.names = ["date", "ticker"]
    df = df.reset_index().merge(m.loc[reb].reset_index(names="date"), on="date", how="left")
    df["reb_idx"] = df["date"].map({d: i for i, d in enumerate(reb)})
    df["excess_5"] = df["fwd_5"] - df["spy_fwd_5"]
    df["y"] = (df["excess_5"] > 0).astype(int)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + ["fwd_5", "spy_fwd_5"])
    return df.sort_values(["date", "ticker"]).reset_index(drop=True)
