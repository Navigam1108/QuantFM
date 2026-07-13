from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest


@pytest.fixture()
def sample_bars() -> pl.DataFrame:
    """A deterministic multi-asset OHLCV panel with enough feature warm-up."""

    rng = np.random.default_rng(42)
    start = datetime(2021, 1, 4)
    rows: list[dict[str, object]] = []
    for asset_index in range(4):
        price = 40.0 + asset_index * 10.0
        for day in range(180):
            timestamp = start + timedelta(days=day)
            open_price = price * (1 + rng.normal(0, 0.005))
            close = open_price * (1 + rng.normal(0.0005, 0.01))
            rows.append(
                {
                    "timestamp": timestamp,
                    "asset_id": f"A{asset_index}",
                    "open": open_price,
                    "high": max(open_price, close) * 1.01,
                    "low": min(open_price, close) * 0.99,
                    "close": close,
                    "volume": float(1_000_000 + asset_index * 10_000 + day),
                }
            )
            price = close
    return pl.DataFrame(rows)
