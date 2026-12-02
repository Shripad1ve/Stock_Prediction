"""Load daily OHLCV data. Order of preference:
1. cached CSV in data/  2. yfinance download  3. simulated prices (so code always runs).
"""
import numpy as np
import pandas as pd

from config import DATA_DIR, TICKER, START, END, RANDOM_STATE


def _simulate(n_days: int = 2500) -> pd.DataFrame:
    """Geometric Brownian motion with volatility clustering. For DEMO only."""
    rng = np.random.default_rng(RANDOM_STATE)
    vol = np.empty(n_days)
    vol[0] = 0.012
    for t in range(1, n_days):
        vol[t] = 0.0005 + 0.9 * vol[t - 1] + 0.1 * abs(rng.normal(0, 0.012))
    ret = rng.normal(0.0004, 1.0, n_days) * vol
    close = 1000 * np.exp(np.cumsum(ret))
    idx = pd.bdate_range("2015-01-01", periods=n_days)
    spread = np.abs(rng.normal(0, 0.006, n_days))
    df = pd.DataFrame(
        {
            "Open": close * (1 + rng.normal(0, 0.002, n_days)),
            "High": close * (1 + spread),
            "Low": close * (1 - spread),
            "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, n_days),
        },
        index=idx,
    )
    df.index.name = "Date"
    return df


def load_prices() -> tuple[pd.DataFrame, str]:
    """Returns (dataframe, source_label)."""
    DATA_DIR.mkdir(exist_ok=True)
    cache = DATA_DIR / f"{TICKER.replace('^', '')}.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True), f"cached {cache.name}"
    try:
        import yfinance as yf

        df = yf.download(TICKER, start=START, end=END, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):       # newer yfinance returns 2-level columns
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        if len(df) < 500:
            raise ValueError("too few rows downloaded")
        df.to_csv(cache)
        return df, f"yfinance {TICKER}"
    except Exception as exc:  # no internet, library missing, bad ticker...
        print(f"[data_loader] Real data unavailable ({exc}). Using SIMULATED prices.")
        df = _simulate()
        df.to_csv(DATA_DIR / "simulated_prices.csv")
        return df, "SIMULATED data (demo only)"
