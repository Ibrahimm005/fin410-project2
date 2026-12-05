# Results summary (quick run)

Test years: 2022 to 2026. Gradient boosting settings chosen on 2015: {"max_depth": 5, "learning_rate": 0.1}

## Classification

| model                 |   auc_pooled |   auc_within_date_mean |   accuracy |   log_loss |
|:----------------------|-------------:|-----------------------:|-----------:|-----------:|
| momentum_rule         |       0.5177 |                 0.5199 |   nan      |   nan      |
| logistic              |       0.5033 |                 0.5037 |     0.5056 |     0.6937 |
| random_forest         |       0.5125 |                 0.5124 |     0.5137 |     0.6935 |
| gradient_boosting     |       0.5121 |                 0.5078 |     0.5093 |     0.7003 |
| always_majority_class |       0.5    |                 0.5    |     0.511  |     0.6929 |

## AUC by test year

|   year |   momentum_rule |   logistic |   random_forest |   gradient_boosting |
|-------:|----------------:|-----------:|----------------:|--------------------:|
|   2022 |          0.511  |     0.4967 |          0.5095 |              0.5178 |
|   2023 |          0.4929 |     0.513  |          0.4882 |              0.4963 |
|   2024 |          0.5431 |     0.5008 |          0.5351 |              0.5172 |
|   2025 |          0.5154 |     0.5055 |          0.4966 |              0.489  |
|   2026 |          0.5269 |     0.4847 |          0.5012 |              0.5337 |

## Backtest (weekly, top 10% of stocks by score)

| strategy                                |   total_return |   annual_return |   annual_volatility |   sharpe_ratio |   max_drawdown |   weeks_beating_spy |
|:----------------------------------------|---------------:|----------------:|--------------------:|---------------:|---------------:|--------------------:|
| SPY (buy and hold)                      |         0.5377 |          0.0926 |              0.1629 |         0.6255 |        -0.2302 |            nan      |
| All stocks, equal weight                |         0.6109 |          0.1031 |              0.1746 |         0.6502 |        -0.206  |            nan      |
| momentum_rule: top 10%, after costs     |         3.3545 |          0.3534 |              0.3497 |         1.0394 |        -0.2646 |              0.5347 |
| logistic: top 10%, after costs          |         1.1347 |          0.1688 |              0.2829 |         0.6914 |        -0.2386 |              0.5061 |
| random_forest: top 10%, after costs     |         0.6491 |          0.1084 |              0.2972 |         0.4943 |        -0.2806 |              0.4939 |
| gradient_boosting: top 10%, after costs |         0.4969 |          0.0865 |              0.2479 |         0.4575 |        -0.2876 |              0.4939 |

## Top 8 features by mean |SHAP| (gradient boosting)

| feature      |   mean_abs_shap |
|:-------------|----------------:|
| yield_10y    |         0.08974 |
| spy_vol_21   |         0.04765 |
| vix_chg_5    |         0.04204 |
| spy_mom_63   |         0.03847 |
| yield_chg_21 |         0.03776 |
| rank_mom_126 |         0.03122 |
| spy_mom_21   |         0.03104 |
| rank_mom_21  |         0.03028 |
