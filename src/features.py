"""Technical indicators + target construction, using only pandas/numpy.

LEAKAGE RULE: every feature at row t uses data up to and including day t.
The target at row t is the return from t to t+1 (the future). Never mix them up.
"""
import numpy as np
import pandas as pd


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def macd(close: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    line = ema_fast - ema_slow
    sig = line.ewm(span=signal, adjust=False).mean()
    return line, sig, line - sig


def bollinger(close: pd.Series, window: int = 20, k: float = 2.0):
    mid = close.rolling(window).mean()
    std = close.rolling(window).std()
    upper, lower = mid + k * std, mid - k * std
    pct_b = (close - lower) / (upper - lower)       # where price sits inside the bands
    width = (upper - lower) / mid                   # volatility proxy
    return pct_b, width


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    c = df["Close"]

    out["ret_1d"] = c.pct_change()
    out["ret_5d"] = c.pct_change(5)
    out["ret_10d"] = c.pct_change(10)
    out["vol_10d"] = out["ret_1d"].rolling(10).std()
    out["vol_20d"] = out["ret_1d"].rolling(20).std()

    out["rsi_14"] = rsi(c)
    line, sig, hist = macd(c)
    out["macd"] = line / c                           # normalised so it is comparable over time
    out["macd_signal"] = sig / c
    out["macd_hist"] = hist / c

    for w in (5, 20, 50):                            # distance from moving averages
        out[f"dist_sma_{w}"] = c / c.rolling(w).mean() - 1
    out["sma_5_20"] = c.rolling(5).mean() / c.rolling(20).mean() - 1

    out["bb_pctb"], out["bb_width"] = bollinger(c)
    out["vol_ratio"] = df["Volume"] / df["Volume"].rolling(20).mean()

    # ---- targets (look FORWARD) ----
    out["target_ret"] = c.pct_change().shift(-1)     # next-day return
    out["target_up"] = (out["target_ret"] > 0).astype(int)

    return out.replace([np.inf, -np.inf], np.nan).dropna()


FEATURE_COLS = [
    "ret_1d", "ret_5d", "ret_10d", "vol_10d", "vol_20d", "rsi_14",
    "macd", "macd_signal", "macd_hist", "dist_sma_5", "dist_sma_20",
    "dist_sma_50", "sma_5_20", "bb_pctb", "bb_width", "vol_ratio",
]
