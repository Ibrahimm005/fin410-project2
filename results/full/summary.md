# Results summary (full run)

Test years: 2016 to 2026. Gradient boosting settings chosen on 2015: {"max_depth": 5, "learning_rate": 0.1}

## Classification

| model                 |   auc_pooled |   auc_within_date_mean |   accuracy |   log_loss |
|:----------------------|-------------:|-----------------------:|-----------:|-----------:|
| momentum_rule         |       0.5074 |                 0.5079 |   nan      |   nan      |
| logistic              |       0.5038 |                 0.5054 |     0.5032 |     0.6938 |
| random_forest         |       0.5143 |                 0.5121 |     0.5131 |     0.6933 |
| gradient_boosting     |       0.51   |                 0.5067 |     0.5057 |     0.7117 |
| always_majority_class |       0.5    |                 0.5    |     0.5011 |     0.6931 |

## AUC by test year

|   year |   momentum_rule |   logistic |   random_forest |   gradient_boosting |
|-------:|----------------:|-----------:|----------------:|--------------------:|
|   2016 |          0.4825 |     0.4754 |          0.5127 |              0.5086 |
|   2017 |          0.5182 |     0.5145 |          0.5224 |              0.5099 |
|   2018 |          0.5162 |     0.5031 |          0.5026 |              0.4967 |
|   2019 |          0.5058 |     0.5033 |          0.534  |              0.5228 |
|   2020 |          0.5129 |     0.5096 |          0.5032 |              0.4984 |
|   2021 |          0.4839 |     0.4839 |          0.4966 |              0.5138 |
|   2022 |          0.5108 |     0.5087 |          0.5328 |              0.5403 |
|   2023 |          0.4959 |     0.4859 |          0.4802 |              0.4972 |
|   2024 |          0.5303 |     0.5191 |          0.5313 |              0.5238 |
|   2025 |          0.5155 |     0.5187 |          0.5124 |              0.496  |
|   2026 |          0.5099 |     0.4969 |          0.5148 |              0.4909 |

## Backtest (weekly, top 10% of stocks by score)

| strategy                                |   total_return |   annual_return |   annual_volatility |   sharpe_ratio |   max_drawdown |   weeks_beating_spy |
|:----------------------------------------|---------------:|----------------:|--------------------:|---------------:|---------------:|--------------------:|
| SPY (buy and hold)                      |         2.5653 |          0.124  |              0.1629 |         0.8009 |        -0.3212 |            nan      |
| All stocks, equal weight                |         3.7743 |          0.1546 |              0.1752 |         0.9103 |        -0.3639 |            nan      |
| momentum_rule: top 10%, after costs     |         9.0627 |          0.2366 |              0.2416 |         1.0022 |        -0.3594 |              0.5712 |
| logistic: top 10%, after costs          |         3.512  |          0.1486 |              0.2264 |         0.7267 |        -0.3822 |              0.5036 |
| random_forest: top 10%, after costs     |         5.6309 |          0.19   |              0.2649 |         0.7913 |        -0.5341 |              0.5128 |
| gradient_boosting: top 10%, after costs |         4.1347 |          0.1624 |              0.2413 |         0.7446 |        -0.4578 |              0.5146 |

## Top 8 features by mean |SHAP| (gradient boosting)

| feature      |   mean_abs_shap |
|:-------------|----------------:|
| yield_10y    |         0.17169 |
| yield_chg_21 |         0.05923 |
| spy_mom_63   |         0.0549  |
| vix_chg_5    |         0.05091 |
| spy_vol_21   |         0.04421 |
| spy_mom_21   |         0.03795 |
| rank_mom_252 |         0.03031 |
| vix          |         0.0296  |
