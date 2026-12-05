"""Data understanding: size of the dataset, target balance, return distribution, feature correlations."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from features import FEATURES


def run_eda(prices, df, out_dir):
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    per_year = df.groupby(df["date"].dt.year).agg(rows=("y", "size"), stocks=("ticker", "nunique"),
                                                  beat_spy_rate=("y", "mean"))
    per_year.round(4).to_csv(out_dir / "eda_rows_per_year.csv")

    summary = {
        "daily_price_rows": int(len(prices)),
        "stocks_downloaded": int(prices["ticker"].nunique()),
        "model_rows": int(len(df)),
        "stocks_in_model_data": int(df["ticker"].nunique()),
        "rebalance_dates": int(df["date"].nunique()),
        "first_rebalance": str(df["date"].min().date()),
        "last_rebalance": str(df["date"].max().date()),
        "share_beating_spy": round(float(df["y"].mean()), 4),
        "median_5d_excess_return": round(float(df["excess_5"].median()), 5),
        "missing_close_share": round(float(prices["close"].isna().mean()), 5),
    }
    (out_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(per_year.index, per_year["beat_spy_rate"], color="#2a9d8f")
    ax.axhline(0.5, color="black", lw=1, ls="--")
    ax.set_ylim(0.3, 0.7)
    ax.set_xticks(per_year.index, per_year.index, rotation=45)
    ax.set_title("Share of stocks that beat SPY over the next 5 days, by year")
    ax.set_ylabel("share of rows with y = 1")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_target_rate_by_year.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["excess_5"].clip(-0.2, 0.2), bins=120, color="#264653")
    ax.axvline(0, color="red", lw=1)
    ax.set_title("5 day return minus SPY 5 day return (clipped at +/-20%)")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_excess_return_hist.png", dpi=120)
    plt.close(fig)

    corr = df[FEATURES].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=90, fontsize=7)
    ax.set_yticks(range(len(FEATURES)), FEATURES, fontsize=7)
    fig.colorbar(im)
    ax.set_title("Feature correlations")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_feature_correlation.png", dpi=120)
    plt.close(fig)

    # how well does each single feature rank stocks? mean per-date correlation with the excess return
    ic = {f: df.groupby("date")[[f, "excess_5"]].corr(method="spearman").xs(f, level=1)["excess_5"].mean()
          for f in FEATURES if f.startswith("rank_")}
    (out_dir / "eda_feature_ic.csv").write_text(
        "feature,mean_rank_correlation_with_next_5d_excess_return\n" +
        "\n".join(f"{k},{np.round(v, 5)}" for k, v in sorted(ic.items(), key=lambda x: -abs(x[1]))))
    return summary
