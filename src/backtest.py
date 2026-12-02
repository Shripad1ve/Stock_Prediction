"""Turn predictions into a long/flat strategy and compare with buy-and-hold."""
import numpy as np
import pandas as pd

from config import TRANSACTION_COST

TRADING_DAYS = 252


def run_backtest(test: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    """Position at close of day t (1 = long, 0 = cash) is decided from the model's
    prediction for day t+1. target_ret already equals the t -> t+1 return, so no extra shift."""
    pos = (pred > 0).astype(int)
    pos_s = pd.Series(pos, index=test.index)
    trades = pos_s.diff().abs().fillna(0)
    strat = pos_s * test["target_ret"] - trades * TRANSACTION_COST
    bh = test["target_ret"]
    return pd.DataFrame({"strategy": strat, "buy_hold": bh, "position": pos_s})


def metrics(returns: pd.Series, rf_annual: float = 0.0) -> dict:
    equity = (1 + returns).cumprod()
    years = len(returns) / TRADING_DAYS
    cagr = equity.iloc[-1] ** (1 / years) - 1
    vol = returns.std() * np.sqrt(TRADING_DAYS)
    excess = returns - rf_annual / TRADING_DAYS
    sharpe = excess.mean() / returns.std() * np.sqrt(TRADING_DAYS) if returns.std() > 0 else np.nan
    drawdown = equity / equity.cummax() - 1
    return {
        "CAGR": cagr, "Volatility": vol, "Sharpe": sharpe,
        "MaxDrawdown": drawdown.min(), "TotalReturn": equity.iloc[-1] - 1,
    }
