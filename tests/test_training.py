from __future__ import annotations

import json

import polars as pl

from quantlab.config import TrainingConfig
from quantlab.datasets import build_labelled_panel, write_manifest
from quantlab.training import run_walk_forward_training


def test_training_writes_unique_oos_ledger(sample_bars: pl.DataFrame, tmp_path) -> None:
    panel_path = tmp_path / "panel.parquet"
    manifest_path = tmp_path / "dataset_manifest.json"
    panel = build_labelled_panel(sample_bars)
    panel.write_parquet(panel_path)
    manifest = write_manifest(manifest_path, panel_path, 1)
    config = TrainingConfig.model_validate(
        {
            "run": {"name_prefix": "test"},
            "dataset": {
                "manifest": str(manifest_path),
                "feature_set": "technical_v1",
                "task": "regression",
                "target": "target_return_1d",
            },
            "walk_forward": {
                "train_sessions": 80,
                "validation_sessions": 20,
                "test_sessions": 20,
                "step_sessions": 20,
                "embargo_sessions": 1,
            },
            "model": {"default": "ridge"},
            "artifacts": {"output_root": str(tmp_path / "runs")},
        }
    )
    result = run_walk_forward_training(panel, manifest, config)
    predictions = pl.read_parquet(result.predictions_path)
    assert result.fold_count >= 1
    assert predictions.height > 0
    assert (
        predictions.select(pl.struct("decision_timestamp", "asset_id").is_duplicated().any()).item()
        is False
    )
    metrics = json.loads(result.metrics_path.read_text(encoding="utf-8"))
    assert metrics["rows"] == predictions.height
