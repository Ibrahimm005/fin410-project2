# Report outline (write the final version in your own words, max 4 pages)

Save the finished report as `report/report.pdf` or `report/report.md` and delete this outline.
Facts to use are listed under each heading. Numbers come from `results/full/` after your full run.

## Key numbers from our full run (results/full/)
- 501 stocks downloaded (AES, TECH had no Yahoo data), 1,994,388 daily rows, 373,138 stock weeks, test 2016 to 2026.
- Share of rows beating SPY: 50.2% overall; lowest 46.9% in 2024, highest 53.0% in 2022 (`eda_rows_per_year.csv`).
- Best single feature by rank correlation with next week's excess return: 12 minus 1 month momentum, only 0.017 (`eda_feature_ic.csv`).
- AUC: random forest 0.514, gradient boosting 0.510, momentum rule 0.507, logistic 0.504. Goal was 0.55. Majority class accuracy 0.501.
- Random forest AUC by year: lowest 0.480 (2023), highest 0.534 (2019).
- Gradient boosting log loss 0.712 vs 0.693 for always guessing the average: overconfident.
- Tuning on 2015 chose depth 5, learning rate 0.1 (validation AUC 0.529).
- Annual return after costs: SPY 12.4%, equal weight all stocks 15.5%, momentum rule 23.7%, random forest 19.0%, gradient boosting 16.2%, logistic 14.9%.
- Sharpe: SPY 0.80, equal weight 0.91, momentum 1.00, RF 0.79, GB 0.74, logistic 0.73. Max drawdown: SPY -32%, RF -53%.
- Costs: gradient boosting 25.0% a year before costs vs 16.2% after; random forest 25.3% vs 19.0%.
- Top 10% minus bottom 10% (before costs): RF 12.6% a year, GB 9.8%, logistic 1.0%, momentum rule 0.6%.
- SHAP top features: 10 year yield (0.172), yield 1 month change (0.059), SPY 3 month trend (0.055), VIX 5 day change (0.051). Market features dominate.

## 1. Question and goal (about half a page)
- Can a model using only data known today predict which S&P 500 stocks beat SPY over the next 5 trading days?
- Proposal goals: AUC above 0.55 on years the model never saw, and a top 10% portfolio that beats buy and hold SPY after costs, with Sharpe ratio and max drawdown.

## 2. Data (about half a page)
- Yahoo Finance via yfinance, 503 current S&P 500 tickers, 2010 to Nov 2026, plus SPY, VIX, 10 year yield.
- Sizes and share of rows beating SPY: `eda_summary.json`, `eda_rows_per_year.csv`, figure `eda_target_rate_by_year.png`.
- The 5 day excess return is centered near zero with fat tails: `eda_excess_return_hist.png`.
- Which single features line up with next week's excess return: `eda_feature_ic.csv`.

## 3. Method (about 1 page)
- Features, target, one row every 5 days, cross-sectional ranks (see README Approach).
- Models: momentum rule baseline, logistic regression, random forest, gradient boosting (settings picked on 2015: `gb_tuning.csv`). Why we swapped XGBoost for scikit-learn's version (Mac libomp error).
- Walk-forward test 2016 to 2026 with a one week gap. Why a random train/test split would leak the future.
- Backtest rules and the 10 bps cost.

## 4. Results (about 1 page)
- Table: AUC (pooled and within date), accuracy vs the always majority class baseline: `metrics.csv`.
- AUC by year: `auc_by_year.csv`. Which years worked, which did not (2020 COVID, 2022 rate hikes?).
- Backtest table and `backtest_growth.png`: annual return, Sharpe, max drawdown vs SPY, before and after costs.
- SHAP (`shap_summary.png`, `shap_importance.csv`) and logistic coefficients: which features mattered and in which direction.
- Did we reach the goal? Say it plainly, even if the answer is no.

## 5. What worked, what did not (about half a page)
- Did the ML models beat the simple momentum rule? If not, why might that be?
- Small AUCs can still matter in trading, or can disappear after costs. Which happened here?
- What we did not do: LSTM (stretch goal), tuning random forest, more data (fundamentals, news).
- Limitations: survivorship bias, price return without dividends, trading at the signal close, fixed cost.

## 6. Working with an AI coding agent (about half a page)
- What it did well, what we had to check or fix, what we would do differently. Use `ai_log/`.
