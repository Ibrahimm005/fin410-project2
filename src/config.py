"""All settings in one place. Two configurations: FULL (the reported results) and QUICK (a few minutes)."""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # repo root, so every path is relative to the clone
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
TICKER_FILE = DATA_DIR / "sp500_constituents.csv"

SEED = 42
HORIZON = 5            # predict the next 5 trading days
COST_BPS = 10          # trading cost per side, in basis points
TOP_FRACTION = 0.10    # long the top 10% of stocks by model score
PERIODS_PER_YEAR = 252 / HORIZON

START = "2010-01-01"
END = "2026-12-01"     # yfinance end date is exclusive, so data runs through 2026-11-30
MARKET_TICKERS = {"SPY": "spy", "^VIX": "vix", "^TNX": "tnx"}


@dataclass
class RunConfig:
    name: str
    n_tickers: int | None             # None = all tickers in the list
    test_years: list = field(default_factory=list)
    tune_train_end: int = 2014         # tuning: train on years up to this one
    tune_val_year: int = 2015          # tuning: validate on this year (before any test year)
    gb_trees: int = 300
    rf_trees: int = 200
    rf_max_samples: float = 0.2
    shap_rows: int = 5000

    @property
    def results_dir(self) -> Path:
        return ROOT / "results" / self.name


FULL = RunConfig(name="full", n_tickers=None, test_years=list(range(2016, 2027)))
QUICK = RunConfig(name="quick", n_tickers=60, test_years=[2022, 2023, 2024, 2025, 2026],
                  gb_trees=150, rf_trees=100, rf_max_samples=0.5, shap_rows=2000)
