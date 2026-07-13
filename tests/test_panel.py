from __future__ import annotations

import math

import polars as pl

from quantlab.datasets import build_labelled_panel


def test_label_uses_next_open_to_future_open(sample_bars: pl.DataFrame) -> None:
    panel = build_labelled_panel(sample_bars, horizon_sessions=1)
    row = panel.filter(pl.col("asset_id") == "A0").sort("timestamp").row(30, named=True)
    bars = sample_bars.filter(pl.col("asset_id") == "A0").sort("timestamp")
    timestamp_index = bars.get_column("timestamp").to_list().index(row["timestamp"])
    expected = bars["open"][timestamp_index + 2] / bars["open"][timestamp_index + 1] - 1.0
    assert math.isclose(row["target_return_1d"], expected, rel_tol=1e-12)
    assert row["label_end_timestamp"] == bars["timestamp"][timestamp_index + 2]
