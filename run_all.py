"""Single entry point. Reproduces every number and figure in the README.

    python run_all.py           full run (all S&P 500 stocks, test years 2016 to 2026)
    python run_all.py --quick   quick run (60 stocks, test years 2022 to 2026, a few minutes)
    add --refresh to download the data again instead of using data/raw/
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from backtest import run_backtest                         # noqa: E402
from config import FULL, QUICK, SEED                     # noqa: E402
from download_data import download, fingerprint          # noqa: E402
from eda import run_eda                                  # noqa: E402
from explain import run_shap                             # noqa: E402
from features import build_dataset                       # noqa: E402
from models import score, tune_gradient_boosting, walk_forward     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    cfg = QUICK if args.quick else FULL
    random.seed(SEED)
    np.random.seed(SEED)
    out = cfg.results_dir
    (out / "figures").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"[1/6] Data ({cfg.name} run)")
    prices, market = download(cfg.n_tickers, refresh=args.refresh)
    print("   ", fingerprint(prices, market, out))

    print("[2/6] Features and target")
    df = build_dataset(prices, market)

    print("[3/6] Data understanding")
    print("   ", run_eda(prices, df, out))

    print("[4/6] Tuning gradient boosting on the validation year")
    gb_params = tune_gradient_boosting(df, cfg, out)
    print("    chosen:", gb_params)

    print("[5/6] Walk-forward training and testing")
    preds = walk_forward(df, cfg, gb_params)
    preds.to_parquet(out / "predictions.parquet", index=False)
    metrics, yearly = score(preds)
    metrics.to_csv(out / "metrics.csv", index=False)
    yearly.to_csv(out / "auc_by_year.csv")
    bt = run_backtest(preds, out)

    print("[6/6] Explaining the model with SHAP")
    shap_imp = run_shap(df, cfg, gb_params, out)

    write_summary(out, cfg, metrics, yearly, bt, shap_imp, gb_params)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} minutes. Results in {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")


def write_summary(out, cfg, metrics, yearly, bt, shap_imp, gb_params):
    keep = ["SPY (buy and hold)", "All stocks, equal weight"] + \
        [s for s in bt["strategy"] if s.endswith("top 10%, after costs")]
    lines = [f"# Results summary ({cfg.name} run)", "",
             f"Test years: {cfg.test_years[0]} to {cfg.test_years[-1]}. Gradient boosting settings chosen on "
             f"{cfg.tune_val_year}: {json.dumps(gb_params)}", "",
             "## Classification", "", metrics.to_markdown(index=False), "",
             "## AUC by test year", "", yearly.to_markdown(), "",
             "## Backtest (weekly, top 10% of stocks by score)", "",
             bt[bt["strategy"].isin(keep)].to_markdown(index=False), "",
             "## Top 8 features by mean |SHAP| (gradient boosting)", "",
             shap_imp.sort_values("mean_abs_shap", ascending=False).head(8).round(5).to_markdown(index=False), ""]
    (out / "summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
