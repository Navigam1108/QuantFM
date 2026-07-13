"""Canonical OHLCV bar validation.

The first implementation intentionally accepts local CSV/Parquet snapshots only.
Provider adapters will persist raw responses before calling this module.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

REQUIRED_BAR_COLUMNS = ("timestamp", "asset_id", "open", "high", "low", "close", "volume")


def _normalise_timestamp(frame: pl.DataFrame) -> pl.DataFrame:
    dtype = frame.schema["timestamp"]
    if dtype == pl.Date:
        return frame.with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
    if dtype == pl.Utf8:
        return frame.with_columns(
            pl.col("timestamp").str.to_datetime(strict=False, time_unit="us").alias("timestamp")
        )
    return frame.with_columns(pl.col("timestamp").cast(pl.Datetime("us"), strict=False))


def validate_bars(frame: pl.DataFrame) -> pl.DataFrame:
    """Validate and canonicalise a daily OHLCV snapshot.

    The function fails closed: it never silently drops bad bars.  Downstream code
    can only receive an ordered, unique asset/session panel whose OHLC invariants
    are true.
    """

    missing = sorted(set(REQUIRED_BAR_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {', '.join(missing)}")

    canonical = _normalise_timestamp(frame).with_columns(
        pl.col("asset_id").cast(pl.Utf8),
        *[pl.col(column).cast(pl.Float64, strict=False) for column in REQUIRED_BAR_COLUMNS[2:]],
    )

    null_counts = canonical.select(
        [pl.col(column).null_count().alias(column) for column in REQUIRED_BAR_COLUMNS]
    ).row(0, named=True)
    required_nulls = {name: count for name, count in null_counts.items() if count}
    if required_nulls:
        raise ValueError(f"Required OHLCV values contain nulls: {required_nulls}")

    duplicate_count = canonical.select(
        pl.struct("asset_id", "timestamp").is_duplicated().sum()
    ).item()
    if duplicate_count:
        raise ValueError(f"Found {duplicate_count} duplicate (asset_id, timestamp) OHLCV bars.")

    invalid = canonical.filter(
        (pl.col("low") > pl.col("high"))
        | (pl.col("open") < pl.col("low"))
        | (pl.col("open") > pl.col("high"))
        | (pl.col("close") < pl.col("low"))
        | (pl.col("close") > pl.col("high"))
        | (pl.col("volume") < 0)
        | (pl.col("open") <= 0)
        | (pl.col("high") <= 0)
        | (pl.col("low") <= 0)
        | (pl.col("close") <= 0)
    )
    if invalid.height:
        examples = invalid.select("asset_id", "timestamp").head(5).to_dicts()
        raise ValueError(f"Found {invalid.height} invalid OHLCV bars; examples: {examples}")

    return canonical.sort("timestamp", "asset_id")


def read_bars_csv(path: Path) -> pl.DataFrame:
    """Read and validate a local CSV snapshot with parseable timestamps."""

    return validate_bars(pl.read_csv(path, try_parse_dates=True))
