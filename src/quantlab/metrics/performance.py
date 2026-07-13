"""Economic metrics for the initial daily vectorised backtest ledger."""

from __future__ import annotations

import math

import numpy as np
import polars as pl


def performance_metrics(
    ledger: pl.DataFrame, annualisation_sessions: int = 252
) -> dict[str, float | int]:
    """Calculate risk/return and implementation metrics from daily net returns."""

    if ledger.is_empty():
        raise ValueError("Cannot calculate performance metrics from an empty backtest ledger.")
    returns = ledger["net_return"].to_numpy()
    equity = ledger["equity"].to_numpy()
    periods = len(returns)
    volatility = (
        float(np.std(returns, ddof=1) * math.sqrt(annualisation_sessions))
        if periods > 1
        else float("nan")
    )
    mean_return = float(np.mean(returns))
    daily_std = float(np.std(returns, ddof=1)) if periods > 1 else float("nan")
    sharpe = (
        float(mean_return / daily_std * math.sqrt(annualisation_sessions))
        if daily_std and not math.isnan(daily_std)
        else float("nan")
    )
    running_peak = np.maximum.accumulate(equity)
    drawdown = equity / running_peak - 1.0
    annual_return = float(equity[-1] ** (annualisation_sessions / periods) - 1.0)
    return {
        "periods": periods,
        "total_return": float(equity[-1] - 1.0),
        "annual_return": annual_return,
        "annual_volatility": volatility,
        "sharpe": sharpe,
        "max_drawdown": float(np.min(drawdown)),
        "average_turnover": float(ledger["turnover"].mean()),
        "total_trading_cost": float(ledger["trading_cost"].sum()),
        "total_borrow_cost": float(ledger["borrow_cost"].sum()),
    }
