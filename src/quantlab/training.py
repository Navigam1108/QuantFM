"""The first end-to-end walk-forward training runner."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from quantlab.config import TrainingConfig
from quantlab.datasets.panel import DatasetManifest
from quantlab.metrics import classification_metrics, regression_metrics
from quantlab.models import create_model
from quantlab.validation import WalkForwardSpec, make_walk_forward_folds


@dataclass(frozen=True)
class TrainingRun:
    run_dir: Path
    predictions_path: Path
    metrics_path: Path
    metrics: dict[str, float | int]
    fold_count: int


def _eligible_panel(
    panel: pl.DataFrame, manifest: DatasetManifest, target_column: str
) -> pl.DataFrame:
    required = ["decision_timestamp", "asset_id", target_column, *manifest.feature_columns]
    missing = sorted(set(required) - set(panel.columns))
    if missing:
        raise ValueError(f"Panel is missing required modelling columns: {', '.join(missing)}")
    return panel.select(required).drop_nulls().sort("decision_timestamp", "asset_id")


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str), encoding="utf-8")


def run_walk_forward_training(
    panel: pl.DataFrame,
    manifest: DatasetManifest,
    config: TrainingConfig,
    model_name: str | None = None,
    *,
    profile: str = "default",
) -> TrainingRun:
    """Fit models on chronological folds and persist an OOS prediction ledger."""

    target_column = config.dataset.target
    eligible = _eligible_panel(panel, manifest, target_column)
    dates = eligible.get_column("decision_timestamp").unique(maintain_order=True).to_list()
    split = WalkForwardSpec(
        train_sessions=config.walk_forward.train_sessions,
        validation_sessions=config.walk_forward.validation_sessions,
        test_sessions=config.walk_forward.test_sessions,
        step_sessions=config.walk_forward.step_sessions,
        expanding=config.walk_forward.expanding,
        embargo_sessions=config.walk_forward.embargo_sessions,
    )
    folds = make_walk_forward_folds(dates, split)
    selected_model = (model_name or config.model.default).lower()
    ledgers: list[pl.DataFrame] = []
    model_metadata: list[dict[str, object]] = []

    for fold in folds:
        train = eligible.filter(pl.col("decision_timestamp").is_in(fold.train_dates))
        test = eligible.filter(pl.col("decision_timestamp").is_in(fold.test_dates))
        adapter = create_model(
            selected_model,
            config.dataset.task,
            config.model.params,
            context_max_rows=config.model.tabfm.context_max_rows,
            device=config.compute.device,
        )
        train_features = train.select(manifest.feature_columns).to_numpy()
        test_features = test.select(manifest.feature_columns).to_numpy()
        target = train.get_column(target_column).to_numpy()
        adapter.fit(train_features, target)
        if config.dataset.task == "classification":
            prediction = adapter.predict_proba(test_features)
        else:
            prediction = adapter.predict(test_features)
        ledgers.append(
            test.select("decision_timestamp", "asset_id")
            .with_columns(
                pl.Series("target", test.get_column(target_column).to_numpy()),
                pl.Series("prediction", prediction),
                pl.lit(fold.fold_id).alias("fold_id"),
            )
            .select("decision_timestamp", "asset_id", "fold_id", "target", "prediction")
        )
        model_metadata.append({"fold_id": fold.fold_id, **adapter.metadata()})

    prediction_ledger = pl.concat(ledgers).sort("decision_timestamp", "asset_id")
    if prediction_ledger.select(
        pl.struct("decision_timestamp", "asset_id").is_duplicated().any()
    ).item():
        raise RuntimeError("Walk-forward runner generated duplicate OOS prediction keys.")
    metrics = (
        regression_metrics(prediction_ledger)
        if config.dataset.task == "regression"
        else classification_metrics(prediction_ledger)
    )

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = (
        config.artifacts.output_root / f"{config.run.name_prefix}-{selected_model}-{timestamp}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    predictions_path = run_dir / "oos_predictions.parquet"
    metrics_path = run_dir / "metrics.json"
    prediction_ledger.write_parquet(predictions_path)
    _write_json(metrics_path, metrics)
    _write_json(
        run_dir / "run_manifest.json",
        {
            "created_at": datetime.now(UTC).isoformat(),
            "profile": profile,
            "dataset_manifest": str(config.dataset.manifest),
            "panel_path": manifest.panel_path,
            "target": target_column,
            "features": manifest.feature_columns,
            "model": selected_model,
            "model_metadata": model_metadata,
            "walk_forward": config.walk_forward.model_dump(),
            "compute": config.compute.model_dump(),
            "metrics": metrics,
        },
    )
    return TrainingRun(
        run_dir=run_dir,
        predictions_path=predictions_path,
        metrics_path=metrics_path,
        metrics=metrics,
        fold_count=len(folds),
    )
