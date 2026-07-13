"""A transparent one-period, next-open-to-next-open portfolio simulator.

This initial engine supports daily rebalanced labelled panels. It accounts for
turnover, a fixed one-way all-in trading cost, and daily short borrow. The
event-driven fill, corporate-action, and partial-fill engine remains a later
Stage 8 increment and must not be substituted by this vectorised ledger.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl


@dataclass(frozen=True)
class CostSpec:
    one_way_bps: float = 15.0
    annual_borrow_bps: float = 150.0
    annualisation_sessions: int = 252

    def __post_init__(self) -> None:
        if self.one_way_bps < 0 or self.annual_borrow_bps < 0:
            raise ValueError("Trading and borrow cost assumptions cannot be negative.")
        if self.annualisation_sessions < 1:
            raise ValueError("annualisation_sessions must be positive.")


def run_daily_rebalance(targets: pl.DataFrame, costs: CostSpec = CostSpec()) -> pl.DataFrame:
    """Apply target weights to their labelled next-open return and charge costs."""

    required = {"decision_timestamp", "asset_id", "target", "target_weight"}
    missing = sorted(required - set(targets.columns))
    if missing:
        raise ValueError(f"Target weights are missing backtest columns: {', '.join(missing)}")
    if targets.is_empty():
        return pl.DataFrame(
            schema={
                "decision_timestamp": pl.Datetime("us"),
                "gross_return": pl.Float64,
                "turnover": pl.Float64,
                "trading_cost": pl.Float64,
                "borrow_cost": pl.Float64,
                "net_return": pl.Float64,
                "equity": pl.Float64,
            }
        )

    previous_weights: dict[str, float] = {}
    rows: list[dict[str, float | object]] = []
    equity = 1.0
    for group in targets.partition_by("decision_timestamp", maintain_order=True):
        date = group["decision_timestamp"][0]
        current_weights = {
            record["asset_id"]: float(record["target_weight"])
            for record in group.select("asset_id", "target_weight").to_dicts()
        }
        turnover = sum(
            abs(current_weights.get(asset_id, 0.0) - previous_weights.get(asset_id, 0.0))
            for asset_id in set(current_weights) | set(previous_weights)
        )
        gross_return = float(np.dot(group["target_weight"].to_numpy(), group["target"].to_numpy()))
        trading_cost = turnover * costs.one_way_bps / 10_000.0
        short_exposure = sum(abs(weight) for weight in current_weights.values() if weight < 0)
        borrow_cost = (
            short_exposure * costs.annual_borrow_bps / 10_000.0 / costs.annualisation_sessions
        )
        net_return = gross_return - trading_cost - borrow_cost
        equity *= 1.0 + net_return
        rows.append(
            {
                "decision_timestamp": date,
                "gross_return": gross_return,
                "turnover": turnover,
                "trading_cost": trading_cost,
                "borrow_cost": borrow_cost,
                "net_return": net_return,
                "equity": equity,
            }
        )
        previous_weights = current_weights
    return pl.DataFrame(rows).sort("decision_timestamp")
