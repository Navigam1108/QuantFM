from __future__ import annotations

from datetime import datetime

import polars as pl

from quantlab.backtest import CostSpec, run_daily_rebalance
from quantlab.metrics import performance_metrics
from quantlab.portfolio import equal_weight_targets
from quantlab.signals import SignalSpec, generate_quantile_signals


def _predictions() -> pl.DataFrame:
    rows = []
    for day in range(2):
        for asset in range(10):
            rows.append(
                {
                    "decision_timestamp": datetime(2024, 1, day + 2),
                    "asset_id": f"A{asset}",
                    "fold_id": 0,
                    "target": 0.01 if asset < 2 else -0.01 if asset > 7 else 0.0,
                    "prediction": float(10 - asset),
                }
            )
    return pl.DataFrame(rows)


def test_quantile_signal_equal_weight_and_cost_monotonicity() -> None:
    signals = generate_quantile_signals(
        _predictions(), SignalSpec(long_quantile=0.2, short_quantile=0.2, min_assets=10)
    )
    assert signals.height == 8
    targets = equal_weight_targets(signals)
    exposure = targets.group_by("decision_timestamp").agg(
        pl.col("target_weight").sum().alias("net"),
        pl.col("target_weight").abs().sum().alias("gross"),
    )
    assert exposure["net"].to_list() == [0.0, 0.0]
    assert exposure["gross"].to_list() == [1.0, 1.0]

    low_cost = run_daily_rebalance(targets, CostSpec(one_way_bps=0.0, annual_borrow_bps=0.0))
    high_cost = run_daily_rebalance(targets, CostSpec(one_way_bps=25.0, annual_borrow_bps=500.0))
    assert high_cost["equity"][-1] < low_cost["equity"][-1]
    assert performance_metrics(low_cost)["periods"] == 2
