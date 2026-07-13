from __future__ import annotations

import polars as pl

from quantlab.features import FEATURE_COLUMNS, build_technical_features


def test_features_are_trailing_only(sample_bars: pl.DataFrame) -> None:
    cutoff = sample_bars["timestamp"].unique().sort()[100]
    baseline = build_technical_features(sample_bars)
    future_perturbed = sample_bars.with_columns(
        pl.when(pl.col("timestamp") >= cutoff)
        .then(pl.col("open") * 5.0)
        .otherwise(pl.col("open"))
        .alias("open"),
        pl.when(pl.col("timestamp") >= cutoff)
        .then(pl.col("high") * 5.0)
        .otherwise(pl.col("high"))
        .alias("high"),
        pl.when(pl.col("timestamp") >= cutoff)
        .then(pl.col("low") * 5.0)
        .otherwise(pl.col("low"))
        .alias("low"),
        pl.when(pl.col("timestamp") >= cutoff)
        .then(pl.col("close") * 5.0)
        .otherwise(pl.col("close"))
        .alias("close"),
    )
    perturbed = build_technical_features(future_perturbed)
    before_cutoff = pl.col("timestamp") < cutoff
    actual = baseline.filter(before_cutoff).select("timestamp", "asset_id", *FEATURE_COLUMNS)
    expected = perturbed.filter(before_cutoff).select("timestamp", "asset_id", *FEATURE_COLUMNS)
    assert actual.equals(expected)
