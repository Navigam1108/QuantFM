"""Date-wise, deterministic long/short signal selection."""

from __future__ import annotations

import math
from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class SignalSpec:
    long_quantile: float = 0.10
    short_quantile: float = 0.10
    long_only: bool = False
    min_assets: int = 10

    def __post_init__(self) -> None:
        if not 0 < self.long_quantile <= 0.5:
            raise ValueError("long_quantile must be in (0, 0.5].")
        if not self.long_only and not 0 < self.short_quantile <= 0.5:
            raise ValueError("short_quantile must be in (0, 0.5] for a long-short strategy.")
        if self.min_assets < 1:
            raise ValueError("min_assets must be positive.")


def generate_quantile_signals(predictions: pl.DataFrame, spec: SignalSpec) -> pl.DataFrame:
    """Rank OOS predictions by date and select non-overlapping quantile books."""

    required = {"decision_timestamp", "asset_id", "target", "prediction"}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Prediction ledger is missing signal columns: {', '.join(missing)}")

    rows: list[dict[str, object]] = []
    for group in predictions.partition_by("decision_timestamp", maintain_order=True):
        ordered = group.sort(by=["prediction", "asset_id"], descending=[True, False])
        asset_count = ordered.height
        if asset_count < spec.min_assets:
            continue
        long_count = max(1, math.ceil(asset_count * spec.long_quantile))
        short_count = 0 if spec.long_only else max(1, math.ceil(asset_count * spec.short_quantile))
        if long_count + short_count > asset_count:
            continue

        for rank, row in enumerate(ordered.to_dicts(), start=1):
            if rank <= long_count:
                side = 1
            elif short_count and rank > asset_count - short_count:
                side = -1
            else:
                continue
            rows.append({**row, "rank": rank, "cross_section_size": asset_count, "side": side})

    schema = {
        "decision_timestamp": predictions.schema["decision_timestamp"],
        "asset_id": pl.Utf8,
        "fold_id": predictions.schema.get("fold_id", pl.Int64),
        "target": pl.Float64,
        "prediction": pl.Float64,
        "rank": pl.Int64,
        "cross_section_size": pl.Int64,
        "side": pl.Int8,
    }
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows, schema=schema).sort("decision_timestamp", "rank", "asset_id")
