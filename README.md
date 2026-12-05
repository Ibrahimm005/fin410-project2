# Can Machine Learning Beat the Market?
### Predicting which S&P 500 stocks beat SPY over the next 5 trading days

FIN 410, Fall 2026, Project 2

**Team**
- Ibrahim Rawashdeh ([UCID]@njit.edu): data pipeline, feature engineering, backtest
- Fares Daraghmeh ([UCID]@njit.edu): models, tuning, evaluation, SHAP

---

## The problem

[WRITE IN YOUR OWN WORDS, 1 short paragraph: the question, why a small edge matters, why it is hard (markets are close to efficient), and that a coin flip (50%) is the baseline.]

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

[WRITE IN YOUR OWN WORDS, 1 to 2 paragraphs. The facts to cover:]
- Target: `y = 1` if the stock's 5 day return beats SPY's 5 day return, else 0.
- One row per stock every 5th trading day, so the 5 day targets never overlap.
- 21 features: 14 stock features turned into percentile ranks across all stocks that day (momentum over 1 week to 12 months, 12 minus 1 month momentum, volatility, RSI, distance from 50 and 200 day averages, volume spike, drawdown from 1 year high, beta), plus 7 market features (SPY trend and volatility, VIX level and change, 10 year yield level and change).
- Models: a simple momentum rule with no training (baseline), logistic regression, random forest, gradient boosting (scikit-learn `HistGradientBoostingClassifier`, the same method as XGBoost's histogram mode). We planned XGBoost, but on a Mac it needs an extra system library (libomp), so we used scikit-learn's version to keep the project runnable on any machine with `pip install` only.
- Gradient boosting depth and learning rate picked once on 2015 (validation year, before any test year), see `results/full/gb_tuning.csv`.
- Walk-forward testing: for each year 2016 to 2026, train only on earlier years, then predict that year. The last week before each test year is left out of training so no target overlaps the test period.
- Backtest: each week buy the top 10% of stocks by model score, equal weight, hold 5 days, pay 10 bps per side on the part of the portfolio that changes. Compare with SPY.
- SHAP values to see which features drive the gradient boosting model.

## Results

Test period 2016 to 2026 (full run). Backtest: top 10% of stocks by score, rebalanced weekly, after 10 bps per side.

| Model | AUC | Accuracy | Annual return after costs | Sharpe | Max drawdown |
|---|---|---|---|---|---|
| SPY buy and hold | | | 12.4% | 0.80 | -32.1% |
| All stocks, equal weight | | | 15.5% | 0.91 | -36.4% |
| Momentum rule (baseline, no training) | 0.507 | | 23.7% | 1.00 | -35.9% |
| Logistic regression | 0.504 | 0.503 | 14.9% | 0.73 | -38.2% |
| Random forest | 0.514 | 0.513 | 19.0% | 0.79 | -53.4% |
| Gradient boosting | 0.510 | 0.506 | 16.2% | 0.74 | -45.8% |

Always predicting the majority class gives accuracy 0.501. AUC by year is in `results/full/auc_by_year.csv`, before and after cost returns in `results/full/backtest_summary.csv`, and all tables in `results/full/summary.md`. Figures are in `results/full/figures/`.

[WRITE IN YOUR OWN WORDS, 3 to 5 sentences: did we beat 0.55 AUC, did any strategy beat SPY after costs, which features mattered.]

## How to reproduce

Tested with Python 3.13.17 on macOS (Apple silicon) and Python 3.13 on Linux. Python 3.11 or newer should work. No API keys are needed.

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

[WRITE IN YOUR OWN WORDS. Points to cover: survivorship bias (today's S&P 500 members only), price return without dividends, trading at the signal day's close, the 10 bps cost assumption.]
