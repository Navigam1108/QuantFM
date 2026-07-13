"""Transparent equal-weight long-only and dollar-neutral long-short targets."""

from __future__ import annotations

import polars as pl


def equal_weight_targets(signals: pl.DataFrame, gross_exposure: float = 1.0) -> pl.DataFrame:
    """Assign equal weights while preserving a long-only or dollar-neutral book."""

    if gross_exposure <= 0:
        raise ValueError("gross_exposure must be positive.")
    required = {"decision_timestamp", "asset_id", "side", "target"}
    missing = sorted(required - set(signals.columns))
    if missing:
        raise ValueError(f"Signal ledger is missing portfolio columns: {', '.join(missing)}")

    rows: list[dict[str, object]] = []
    for group in signals.partition_by("decision_timestamp", maintain_order=True):
        records = group.to_dicts()
        long_count = sum(record["side"] == 1 for record in records)
        short_count = sum(record["side"] == -1 for record in records)
        long_only = short_count == 0
        for record in records:
            if record["side"] == 1:
                weight = (
                    gross_exposure / long_count if long_only else gross_exposure / (2 * long_count)
                )
            else:
                weight = -gross_exposure / (2 * short_count)
            rows.append({**record, "target_weight": weight})
    return (
        pl.DataFrame(rows).sort("decision_timestamp", "asset_id")
        if rows
        else signals.with_columns(pl.lit(None, dtype=pl.Float64).alias("target_weight"))
    )
