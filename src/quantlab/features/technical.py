"""Trailing-only daily technical features built with Polars."""

from __future__ import annotations

import polars as pl

from quantlab.data.bars import validate_bars

FEATURE_COLUMNS = (
    "return_1d",
    "log_return_1d",
    "return_5d",
    "return_21d",
    "sma_ratio_5d",
    "sma_ratio_21d",
    "ema_ratio_12d",
    "rsi_14d",
    "macd_12_26",
    "macd_signal_9",
    "atr_ratio_14d",
    "volatility_21d",
    "dollar_volume",
    "volume_ratio_21d",
    "return_5d_rank",
    "return_5d_zscore",
    "day_of_week",
    "month",
    "quarter",
)


def _grouped(expression: pl.Expr, window: int) -> pl.Expr:
    return expression.rolling_mean(window_size=window, min_samples=window).over("asset_id")


def build_technical_features(bars: pl.DataFrame) -> pl.DataFrame:
    """Build a compact, trailing-only feature panel.

    All features use information through the row's close.  The dataset builder
    assigns a next-session execution target, so this function does not imply a
    same-close tradable signal.
    """

    frame = validate_bars(bars)
    previous_close = pl.col("close").shift(1).over("asset_id")
    close_return = (pl.col("close") / previous_close - 1.0).alias("return_1d")

    frame = frame.with_columns(
        close_return,
        pl.col("close").log().sub(previous_close.log()).alias("log_return_1d"),
        (pl.col("close") / pl.col("close").shift(5).over("asset_id") - 1.0).alias("return_5d"),
        (pl.col("close") / pl.col("close").shift(21).over("asset_id") - 1.0).alias("return_21d"),
        (pl.col("close") * pl.col("volume")).alias("dollar_volume"),
        pl.col("timestamp").dt.weekday().alias("day_of_week"),
        pl.col("timestamp").dt.month().alias("month"),
        pl.col("timestamp").dt.quarter().alias("quarter"),
    )
    frame = frame.with_columns(
        (pl.col("close") / _grouped(pl.col("close"), 5) - 1.0).alias("sma_ratio_5d"),
        (pl.col("close") / _grouped(pl.col("close"), 21) - 1.0).alias("sma_ratio_21d"),
        (
            pl.col("close") / pl.col("close").ewm_mean(span=12, adjust=False).over("asset_id") - 1.0
        ).alias("ema_ratio_12d"),
        pl.col("volume")
        .rolling_mean(window_size=21, min_samples=21)
        .over("asset_id")
        .alias("__volume_mean_21d"),
        pl.col("return_1d")
        .rolling_std(window_size=21, min_samples=21)
        .over("asset_id")
        .alias("volatility_21d"),
        pl.max_horizontal(
            pl.col("high") - pl.col("low"),
            (pl.col("high") - previous_close).abs(),
            (pl.col("low") - previous_close).abs(),
        ).alias("__true_range"),
        pl.col("return_1d").clip(lower_bound=0.0).alias("__gain"),
        (-pl.col("return_1d").clip(upper_bound=0.0)).alias("__loss"),
        (
            pl.col("close").ewm_mean(span=12, adjust=False).over("asset_id")
            - pl.col("close").ewm_mean(span=26, adjust=False).over("asset_id")
        ).alias("macd_12_26"),
    )
    frame = frame.with_columns(
        (pl.col("volume") / pl.col("__volume_mean_21d") - 1.0).alias("volume_ratio_21d"),
        pl.col("__true_range")
        .rolling_mean(window_size=14, min_samples=14)
        .over("asset_id")
        .truediv(pl.col("close"))
        .alias("atr_ratio_14d"),
        pl.col("__gain")
        .rolling_mean(window_size=14, min_samples=14)
        .over("asset_id")
        .alias("__avg_gain_14d"),
        pl.col("__loss")
        .rolling_mean(window_size=14, min_samples=14)
        .over("asset_id")
        .alias("__avg_loss_14d"),
        pl.col("macd_12_26").ewm_mean(span=9, adjust=False).over("asset_id").alias("macd_signal_9"),
    )
    frame = frame.with_columns(
        (100.0 - 100.0 / (1.0 + pl.col("__avg_gain_14d") / pl.col("__avg_loss_14d"))).alias(
            "rsi_14d"
        ),
        pl.col("return_5d").rank(method="average").over("timestamp").alias("__return_5d_rank"),
        pl.col("return_5d").mean().over("timestamp").alias("__return_5d_mean"),
        pl.col("return_5d").std().over("timestamp").alias("__return_5d_std"),
    )
    return frame.with_columns(
        (pl.col("__return_5d_rank") / pl.col("return_5d").count().over("timestamp")).alias(
            "return_5d_rank"
        ),
        ((pl.col("return_5d") - pl.col("__return_5d_mean")) / pl.col("__return_5d_std")).alias(
            "return_5d_zscore"
        ),
    ).drop(
        "__volume_mean_21d",
        "__true_range",
        "__gain",
        "__loss",
        "__avg_gain_14d",
        "__avg_loss_14d",
        "__return_5d_rank",
        "__return_5d_mean",
        "__return_5d_std",
    )
