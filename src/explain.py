"""Which features drive the gradient boosting model? SHAP values for the model of the last test year."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from config import SEED
from features import FEATURES
from models import make_model


def run_shap(df, cfg, gb_params, out_dir):
    year = cfg.test_years[-1]
    test = df[df["date"].dt.year == year]
    train = df[df["reb_idx"] < test["reb_idx"].min() - 1]
    model = make_model("gradient_boosting", cfg, gb_params).fit(train[FEATURES], train["y"])
    sample = test[FEATURES].sample(min(cfg.shap_rows, len(test)), random_state=SEED)
    values = shap.TreeExplainer(model).shap_values(sample)

    imp = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(values).mean(axis=0)})
    imp.sort_values("mean_abs_shap", ascending=False).round(5).to_csv(out_dir / "shap_importance.csv", index=False)

    shap.summary_plot(values, sample, show=False, max_display=15, rng=np.random.default_rng(SEED))
    plt.title(f"SHAP values, gradient boosting trained before {year}")
    plt.tight_layout()
    plt.savefig(out_dir / "figures" / "shap_summary.png", dpi=120)
    plt.close("all")

    logit = make_model("logistic", cfg).fit(train[FEATURES], train["y"])
    coefs = pd.DataFrame({"feature": FEATURES, "coefficient_on_scaled_feature": logit[-1].coef_[0]})
    coefs.sort_values("coefficient_on_scaled_feature", key=abs, ascending=False).round(5).to_csv(
        out_dir / "logistic_coefficients.csv", index=False)
    return imp
