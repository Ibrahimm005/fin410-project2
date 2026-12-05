"""Turn predictions into a weekly trading strategy and compare it with SPY.

Each rebalance date: buy the top 10% of stocks by model score, equal weight, hold 5 trading days.
Trading cost: COST_BPS per side on the part of the portfolio that changes.
Assumes we trade at the close of the signal day (a simplification noted in the report).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import COST_BPS, PERIODS_PER_YEAR, TOP_FRACTION
from models import MODELS


def _stats(r):
    growth = (1 + r).cumprod()
    years = len(r) / PERIODS_PER_YEAR
    return {
        "total_return": growth.iloc[-1] - 1,
        "annual_return": growth.iloc[-1] ** (1 / years) - 1,
        "annual_volatility": r.std() * np.sqrt(PERIODS_PER_YEAR),
        "sharpe_ratio": r.mean() / r.std() * np.sqrt(PERIODS_PER_YEAR),
        "max_drawdown": (growth / growth.cummax() - 1).min(),
    }


def strategy_returns(preds, col):
    gross, net, spread, prev = [], [], [], set()
    for date, g in preds.groupby("date"):
        n = max(1, int(round(len(g) * TOP_FRACTION)))
        ranked = g.sort_values(col, ascending=False)
        top = ranked.head(n)
        held = set(top["ticker"])
        turnover = 1.0 if not prev else 1 - len(held & prev) / n
        r = top["fwd_5"].mean()
        gross.append(r)
        net.append(r - 2 * turnover * COST_BPS / 1e4)   # sell old names + buy new names
        spread.append(r - ranked.tail(n)["fwd_5"].mean())
        prev = held
    idx = sorted(preds["date"].unique())
    return pd.Series(gross, idx), pd.Series(net, idx), pd.Series(spread, idx)


def run_backtest(preds, out_dir):
    dates = sorted(preds["date"].unique())
    spy = preds.groupby("date")["spy_fwd_5"].first().reindex(dates)
    equal = preds.groupby("date")["fwd_5"].mean().reindex(dates)

    rows, curves = [], {"SPY (buy and hold)": spy, "All stocks, equal weight": equal}
    for name in ["SPY (buy and hold)", "All stocks, equal weight"]:
        rows.append({"strategy": name, **_stats(curves[name]), "weeks_beating_spy": np.nan})
    for m in MODELS:
        gross, net, spread = strategy_returns(preds, f"p_{m}")
        curves[f"{m} top 10% (after costs)"] = net
        rows.append({"strategy": f"{m}: top 10%, after costs", **_stats(net),
                     "weeks_beating_spy": (net > spy).mean()})
        rows.append({"strategy": f"{m}: top 10%, before costs", **_stats(gross),
                     "weeks_beating_spy": (gross > spy).mean()})
        rows.append({"strategy": f"{m}: top minus bottom 10%, before costs", **_stats(spread),
                     "weeks_beating_spy": np.nan})
    summary = pd.DataFrame(rows).round(4)
    summary.to_csv(out_dir / "backtest_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    for name, r in curves.items():
        ls = "--" if "SPY" in name or "All stocks" in name else "-"
        ax.plot((1 + r).cumprod(), ls=ls, lw=1.6 if "gradient_boosting" in name or "SPY" in name else 1, label=name)
    ax.set_yscale("log")
    ax.set_title("Growth of $1, weekly rebalanced, test period only")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "backtest_growth.png", dpi=120)
    plt.close(fig)
    pd.DataFrame(curves).to_csv(out_dir / "backtest_weekly_returns.csv")
    return summary
