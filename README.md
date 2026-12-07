# Can Machine Learning Beat the Market?
### Predicting which S&P 500 stocks beat SPY over the next 5 trading days

FIN 410, Fall 2026, Project 2

**Team**
- Ibrahim Rawashdeh (ior@njit.edu): data pipeline, feature engineering, backtest
- Fares Daraghmeh (fwd5@njit.edu): models, tuning, evaluation, SHAP

---

## The problem

We want to know if machine learning can pick which S&P 500 stocks will do better than the market (SPY) over the next 5 trading days. Even a small edge matters, because a strategy that trades every week repeats that edge many times a year, and the gains add up. The problem is hard because markets are close to efficient: most public information is already in the price, so future returns look a lot like random noise. Our baseline is a coin flip. If a model can't do better than 50% at telling winners from losers, it has no real skill.

## The dataset

| | |
|---|---|
| Source | Yahoo Finance daily prices through the [`yfinance`](https://github.com/ranaroussi/yfinance) library |
| Stocks | current S&P 500 members (`data/sp500_constituents.csv`, 503 tickers). AES and TECH are excluded because Yahoo returned no data for them on 2026-12-05, leaving 501 |
| Market data | SPY, VIX (`^VIX`), 10 year Treasury yield (`^TNX`), also from Yahoo |
| Period | 2010-01-01 to 2026-11-30 |
| Size | 1,994,388 daily price rows for 501 stocks. 373,138 stock weeks used for modeling (498 stocks with enough history), 799 weekly dates from 2011-01-06 to 2026-11-18 |
| License | Yahoo Finance data is for personal use and is **not redistributed here**. `run_all.py` downloads it into `data/raw/` (ignored by git). The ticker list comes from Wikipedia's "List of S&P 500 companies" via [datasets/s-and-p-500-companies](https://github.com/datasets/s-and-p-500-companies), licensed CC BY-SA 4.0, and is shared under the same license. |

We use Yahoo's split-adjusted `Close` (not `Adj Close`). Its returns do not change when Yahoo re-adjusts old prices for new dividends, so a later download gives the same numbers. `results/full/data_fingerprint.json` records the size of our download so you can compare.

## Approach

For each stock, we set the target to 1 if its 5-day return beat SPY's 5-day return, and 0 if it didn't. We took one row per stock every 5th trading day so that no two targets would overlap in time. Each row has 21 features. 14 of them describe the stock: momentum from 1 week to 12 months, 12-month minus 1-month momentum, volatility, RSI, distance from the 50- and 200-day averages, volume spike, drawdown from the 1-year high, and beta. We turn each of these into a percentile rank across all stocks on that day. The other 7 describe the market as a whole: SPY trend and volatility, VIX level and change, and the 10-year Treasury yield level and change.

We compared four models. The first is a simple momentum rule with no training, which is as our baseline. The other three are logistic regression, random forest, and gradient boosting. For gradient boosting, we used scikit-learn's HistGradientBoostingClassifier instead of XGBoost, since XGBoost needs an extra system library on a Mac and we wanted the project to run anywhere with just pip install. We tuned its depth and learning rate once on 2015, before any test year. We then test with a walk-forward method: for each year from 2016 to 2026, the model trains only on earlier years and then predicts that year. We leave out the last week before each test year so that no training target overlaps the test period. To see if the scores make money, each week we buy the top 10% of stocks by model score in equal weights, hold them for 5 days, pay 10 bps per side on the part of the portfolio that changes, and compare the result to SPY. Last, we use SHAP values to see which features drive the gradient boosting model.

## Results

Test period: 2016 to 2026 (full run). Backtest: top 10% of stocks by score, rebalanced weekly, after 10 bps per side.

| Model | AUC | Accuracy | Annual return after costs | Sharpe | Max drawdown |
|---|---|---|---|---|---|
| SPY buy and hold | | | 12.4% | 0.80 | -32.1% |
| All stocks, equal weight | | | 15.5% | 0.91 | -36.4% |
| Momentum rule (baseline, no training) | 0.507 | | 23.7% | 1.00 | -35.9% |
| Logistic regression | 0.504 | 0.503 | 14.9% | 0.73 | -38.2% |
| Random forest | 0.514 | 0.513 | 19.0% | 0.79 | -53.4% |
| Gradient boosting | 0.510 | 0.506 | 16.2% | 0.74 | -45.8% |

Always predicting the majority class yields an accuracy of 0.501. AUC by year is in `results/full/auc_by_year.csv`, before and after cost returns in `results/full/backtest_summary.csv`, and all tables are in `results/full/summary.md`. Figures are in `results/full/figures/`.

No model got close to our 0.55 AUC goal. The best was random forest at 0.514, and logistic regression at 0.504 was barely better than a coin flip. After costs, every model's annual return beat SPY's 12.4%, but only the momentum rule also had a higher Sharpe ratio (1.00 vs 0.80). The ML models took on much bigger drawdowns, as deep as 53.4% for random forest. A lot of the extra return also comes from equal weighting, since simply holding all stocks equally weighted earned 15.5%. SHAP shows the gradient boosting model leaned mostly on market features: the 10-year yield level was by far the top feature, followed by the yield change, SPY momentum, and VIX change. The first stock-specific feature on the list was 12-month momentum. Market features are the same for every stock on a given day, so they can't help pick one stock over another, which likely explains why the models struggled to rank stocks.

## How to reproduce

Tested with Python 3.13.17 on macOS (Apple Silicon) and Python 3.13 on Linux. Python 3.11 or newer should work. No API keys are needed.

```bash
git clone https://github.com/Ibrahimm005/fin410-project2.git
cd fin410-project2
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_all.py --quick          # about 1 minute: first 60 tickers (59 after exclusions), test years 2022 to 2026
python run_all.py                  # full run: about 5 minutes including the download
```

`run_all.py` is the single entry point. It runs every step in order and writes to `results/quick/` or `results/full/`:

1. `src/download_data.py`: downloads prices into `data/raw/` (skipped if already there; add `--refresh` to download again)
2. `src/features.py`: builds features and the target
3. `src/eda.py`: data understanding tables and figures
4. `src/models.py`: tunes gradient boosting on 2015, then walk-forward training and testing
5. `src/backtest.py`: weekly top 10% strategy vs SPY
6. `src/explain.py`: SHAP values and logistic regression coefficients

All random seeds are fixed (`SEED = 42` in `src/config.py`) and all paths are relative to the repo. Running twice gives identical numbers. Compare your `results/` with ours, starting with `data_fingerprint.json`, `metrics.csv` and `backtest_summary.csv`.

If Yahoo throttles the download, the script retries each batch up to 4 times. If it still fails, wait a few minutes and run the same command again.

## Repository layout

```
run_all.py               single entry point
src/                     pipeline code (config, download, features, eda, models, backtest, explain)
data/                    ticker list (raw prices are downloaded into data/raw/)
results/full/            outputs of the full run (metrics, predictions, figures)
results/quick/           outputs of the quick run
ai_log/                  prompts given to Claude Code and notes on what we kept and fixed
report/                  final report (max 4 pages)
slides/                  proposal and final presentation slides
```

## Limitations

Our results have a few weak spots. The biggest is survivorship bias: we only used stocks that are in the S&P 500 today. These are companies that survived and grew over the period, while firms that shrank, went bankrupt, or got dropped from the index are missing. This likely makes our backtest returns look better than they would have been in real time, especially for the equal weight and momentum strategies. Second, we used price returns without dividends for both the stocks and SPY. This understates total returns, and it slightly hurts high dividend stocks when we compare them to SPY. Third, the backtest assumes we trade at the same day's close that we use to build the signal. In real life we would only know that close after the market shuts, so the earliest realistic trade would be the next day's open, and the results could be worse. Last, we assumed a flat cost of 10 bps per side. That is fair for large, liquid stocks in normal markets, but it ignores wider spreads in volatile periods and price impact on bigger trades. Our strategies rebalance every week, so higher real costs would cut into their returns quickly.
