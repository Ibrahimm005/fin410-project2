"""Download daily prices from Yahoo Finance with yfinance and save them to data/raw/.

We use the split-adjusted Close (not Adj Close). Its returns do not change when Yahoo
re-adjusts history for new dividends, which keeps the numbers repeatable.
"""
import json
import time

import pandas as pd
import yfinance as yf

from config import END, MARKET_TICKERS, RAW_DIR, START, TICKER_FILE

BATCH = 50
RETRIES = 4


# Yahoo returned no data for these on 2026-12-05 ("possibly delisted"). Excluded so every run
# uses the same stocks, even if Yahoo starts returning them again.
EXCLUDED = {"AES", "TECH"}


def load_tickers(n=None):
    t = pd.read_csv(TICKER_FILE)["Symbol"].str.replace(".", "-", regex=False)  # BRK.B -> BRK-B for Yahoo
    t = sorted(t.unique())
    t = t[:n] if n else t
    return [x for x in t if x not in EXCLUDED]


def _download(tickers):
    """Download one batch, retrying on throttling or network errors."""
    for attempt in range(RETRIES):
        try:
            df = yf.download(tickers, start=START, end=END, auto_adjust=False, actions=False,
                             group_by="column", threads=True, progress=False)
            if not df.empty:
                return df
        except Exception as e:  # network or rate-limit error
            print(f"   retry {attempt + 1}/{RETRIES}: {e}")
        time.sleep(5 * (attempt + 1))
    return pd.DataFrame()


def _to_long(df):
    close = df["Close"].stack().rename("close")
    volume = df["Volume"].stack().rename("volume")
    out = pd.concat([close, volume], axis=1).reset_index()
    out.columns = ["date", "ticker", "close", "volume"]
    return out.dropna(subset=["close"])


def download(n_tickers=None, refresh=False):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tag = "all" if n_tickers is None else f"first{n_tickers}"
    price_file, market_file = RAW_DIR / f"prices_{tag}.parquet", RAW_DIR / "market.parquet"

    if refresh or not price_file.exists():
        tickers = load_tickers(n_tickers)
        print(f"Downloading {len(tickers)} stocks from Yahoo Finance ({START} to {END})...")
        parts = []
        for i in range(0, len(tickers), BATCH):
            batch = tickers[i:i + BATCH]
            print(f"  batch {i // BATCH + 1}/{(len(tickers) + BATCH - 1) // BATCH}")
            df = _download(batch)
            if not df.empty:
                parts.append(_to_long(df))
            time.sleep(1)
        prices = pd.concat(parts, ignore_index=True)
        prices["date"] = pd.to_datetime(prices["date"]).dt.tz_localize(None)
        prices.sort_values(["ticker", "date"]).to_parquet(price_file, index=False)

    if refresh or not market_file.exists():
        print("Downloading SPY, VIX and 10 year Treasury yield...")
        df = _download(list(MARKET_TICKERS))
        market = df["Close"].rename(columns=MARKET_TICKERS)
        market.index = pd.to_datetime(market.index).tz_localize(None)
        market.index.name = "date"
        market.reset_index().to_parquet(market_file, index=False)

    return pd.read_parquet(price_file), pd.read_parquet(market_file)


def fingerprint(prices, market, out_dir):
    """Small summary of the downloaded data so a re-run can be compared to ours."""
    fp = {
        "stock_rows": int(len(prices)),
        "tickers": int(prices["ticker"].nunique()),
        "first_date": str(prices["date"].min().date()),
        "last_date": str(prices["date"].max().date()),
        "sum_of_closes": round(float(prices["close"].sum()), 0),
        "spy_rows": int(market["spy"].notna().sum()),
    }
    (out_dir / "data_fingerprint.json").write_text(json.dumps(fp, indent=2))
    return fp
