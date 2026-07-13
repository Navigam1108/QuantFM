"""Time-safe labelled panel generation and immutable manifests."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from quantlab.features.technical import FEATURE_COLUMNS, build_technical_features


@dataclass(frozen=True)
class DatasetManifest:
    panel_path: str
    feature_columns: list[str]
    target_column: str
    horizon_sessions: int
    execution_convention: str
    created_at: str


def build_labelled_panel(bars: pl.DataFrame, horizon_sessions: int = 1) -> pl.DataFrame:
    """Create a next-open to future-open labelled feature panel.

    Features are known after close *t*. The target is the return from the next
    executable open *t+1* through open *t+1+h*. Label-end timestamps are kept
    for the walk-forward splitter's purge/embargo policy.
    """

    if horizon_sessions < 1:
        raise ValueError("horizon_sessions must be at least one.")
    frame = build_technical_features(bars)
    entry_open = pl.col("open").shift(-1).over("asset_id")
    exit_open = pl.col("open").shift(-(horizon_sessions + 1)).over("asset_id")
    label_end = pl.col("timestamp").shift(-(horizon_sessions + 1)).over("asset_id")
    frame = frame.with_columns(
        (exit_open / entry_open - 1.0).alias(f"target_return_{horizon_sessions}d"),
        label_end.alias("label_end_timestamp"),
    ).with_columns(
        (pl.col(f"target_return_{horizon_sessions}d") > 0.0)
        .cast(pl.Int8)
        .alias(f"target_direction_{horizon_sessions}d"),
        pl.lit(True).alias("tradable"),
        pl.col("timestamp").alias("decision_timestamp"),
    )
    return frame.filter(pl.col(f"target_return_{horizon_sessions}d").is_not_null()).sort(
        "decision_timestamp", "asset_id"
    )


def write_manifest(
    manifest_path: Path,
    panel_path: Path,
    horizon_sessions: int,
    target_column: str | None = None,
) -> DatasetManifest:
    """Write the small, immutable reference used by the training CLI."""

    selected_target = target_column or f"target_return_{horizon_sessions}d"
    manifest = DatasetManifest(
        panel_path=str(panel_path.resolve()),
        feature_columns=list(FEATURE_COLUMNS),
        target_column=selected_target,
        horizon_sessions=horizon_sessions,
        execution_convention="features_at_close_t__entry_open_t_plus_1__exit_open_t_plus_1_plus_h",
        created_at=datetime.now(UTC).isoformat(),
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(asdict(manifest), indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def load_manifest(path: Path) -> DatasetManifest:
    """Load and validate a dataset manifest before any model training begins."""

    data = json.loads(path.read_text(encoding="utf-8"))
    manifest = DatasetManifest(**data)
    if not Path(manifest.panel_path).is_file():
        raise FileNotFoundError(
            f"Panel referenced by manifest does not exist: {manifest.panel_path}"
        )
    if not manifest.feature_columns:
        raise ValueError("Dataset manifest has no feature columns.")
    return manifest
