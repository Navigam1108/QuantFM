from __future__ import annotations

import polars as pl
import pytest

from quantlab.data import validate_bars


def test_validate_bars_orders_and_canonicalises(sample_bars: pl.DataFrame) -> None:
    validated = validate_bars(sample_bars.reverse())
    assert validated.height == sample_bars.height
    assert validated["timestamp"].dtype == pl.Datetime("us")
    assert (
        validated.select(pl.struct("asset_id", "timestamp").is_duplicated().any()).item() is False
    )


def test_validate_bars_rejects_bad_ohlc(sample_bars: pl.DataFrame) -> None:
    bad = sample_bars.with_columns(pl.lit(1_000_000.0).alias("low"))
    with pytest.raises(ValueError, match="invalid OHLCV"):
        validate_bars(bad)
