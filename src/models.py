"""Models, one-time tuning, and walk-forward testing.

Walk-forward: for each test year we train only on earlier years, then predict that year.
The last rebalance date before the test year is dropped from training (embargo), because
its 5 day target would reach into the test period.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier

from config import SEED
from features import FEATURES

MODELS = ["momentum_rule", "logistic", "random_forest", "gradient_boosting"]


def make_model(name, cfg, gb_params=None):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=cfg.rf_trees, max_depth=8, min_samples_leaf=200,
                                      max_samples=cfg.rf_max_samples, n_jobs=-1, random_state=SEED)
    if name == "gradient_boosting":
        # scikit-learn's histogram gradient boosting: the same method as XGBoost's "hist" mode,
        # but with no extra system library to install (XGBoost needs libomp on a Mac)
        p = dict(max_depth=4, learning_rate=0.05)
        p.update(gb_params or {})
        return HistGradientBoostingClassifier(max_iter=cfg.gb_trees, min_samples_leaf=200, max_features=0.8,
                                              l2_regularization=1.0, early_stopping=False,
                                              random_state=SEED, **p)
    raise ValueError(name)


def tune_gradient_boosting(df, cfg, out_dir):
    """Pick gradient boosting depth and learning rate on a validation year that comes before every test year."""
    years = df["date"].dt.year
    train, val = df[years <= cfg.tune_train_end], df[years == cfg.tune_val_year]
    train = train[train["reb_idx"] < val["reb_idx"].min() - 1]
    rows = []
    for depth in [3, 5]:
        for lr in [0.03, 0.1]:
            m = make_model("gradient_boosting", cfg, dict(max_depth=depth, learning_rate=lr))
            m.fit(train[FEATURES], train["y"])
            auc = roc_auc_score(val["y"], m.predict_proba(val[FEATURES])[:, 1])
            rows.append(dict(max_depth=depth, learning_rate=lr, val_auc=round(auc, 5)))
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "gb_tuning.csv", index=False)
    best = res.sort_values(["val_auc", "max_depth"], ascending=[False, True]).iloc[0]
    return dict(max_depth=int(best["max_depth"]), learning_rate=float(best["learning_rate"]))


def walk_forward(df, cfg, gb_params):
    preds = []
    for year in cfg.test_years:
        test = df[df["date"].dt.year == year]
        if test.empty:
            continue
        train = df[df["reb_idx"] < test["reb_idx"].min() - 1]   # embargo of one rebalance period
        out = test[["date", "ticker", "y", "fwd_5", "spy_fwd_5", "excess_5"]].copy()
        out["p_momentum_rule"] = test["rank_mom_12_1"].values    # no training: rank by 12-1 momentum
        for name in MODELS[1:]:
            m = make_model(name, cfg, gb_params)
            m.fit(train[FEATURES], train["y"])
            out[f"p_{name}"] = m.predict_proba(test[FEATURES])[:, 1]
        print(f"   {year}: trained on {len(train):,} rows, tested on {len(test):,}")
        preds.append(out)
    return pd.concat(preds, ignore_index=True)


def _date_auc(g, col):
    return roc_auc_score(g["y"], g[col]) if g["y"].nunique() == 2 else np.nan


def score(preds):
    """Classification metrics for each model, overall and by year."""
    base = preds["y"].mean()
    rows, by_year = [], []
    for name in MODELS:
        col = f"p_{name}"
        p = preds[col]
        prob_like = name != "momentum_rule"
        rows.append({
            "model": name,
            "auc_pooled": roc_auc_score(preds["y"], p),
            "auc_within_date_mean": preds.groupby("date").apply(_date_auc, col, include_groups=False).mean(),
            "accuracy": accuracy_score(preds["y"], (p > 0.5).astype(int)) if prob_like else np.nan,
            "log_loss": log_loss(preds["y"], p) if prob_like else np.nan,
        })
        for year, g in preds.groupby(preds["date"].dt.year):
            by_year.append({"model": name, "year": year, "auc_pooled": roc_auc_score(g["y"], g[col])})
    rows.append({"model": "always_majority_class", "auc_pooled": 0.5, "auc_within_date_mean": 0.5,
                 "accuracy": max(base, 1 - base), "log_loss": log_loss(preds["y"], np.full(len(preds), base))})
    metrics = pd.DataFrame(rows).round(4)
    yearly = pd.DataFrame(by_year).pivot(index="year", columns="model", values="auc_pooled")[MODELS].round(4)
    return metrics, yearly
