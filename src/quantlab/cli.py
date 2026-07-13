"""QuantLab command-line interface for the initial vertical slice."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import typer

from quantlab.backtest import CostSpec, run_daily_rebalance
from quantlab.config import TrainingConfig, load_training_config
from quantlab.data import read_bars_csv, validate_bars
from quantlab.datasets import build_labelled_panel, load_manifest, write_manifest
from quantlab.metrics import performance_metrics
from quantlab.portfolio import equal_weight_targets
from quantlab.signals import SignalSpec, generate_quantile_signals
from quantlab.training import run_walk_forward_training

app = typer.Typer(no_args_is_help=True, help="QuantLab research-platform commands.")


@app.command("ingest-csv")
def ingest_csv(
    input_path: Path = typer.Argument(..., exists=True, readable=True),
    output_path: Path = typer.Option(Path("data/processed/bars.parquet"), "--output"),
) -> None:
    """Validate a local OHLCV CSV and persist a canonical Parquet snapshot."""

    bars = read_bars_csv(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bars.write_parquet(output_path)
    typer.echo(f"Validated {bars.height} bars and wrote {output_path.resolve()}")


@app.command("build-dataset")
def build_dataset(
    bars_path: Path = typer.Option(..., "--bars", exists=True, readable=True),
    output_path: Path = typer.Option(Path("data/processed/panel.parquet"), "--output"),
    manifest_path: Path = typer.Option(Path("data/processed/dataset_manifest.json"), "--manifest"),
    horizon_sessions: int = typer.Option(1, "--horizon", min=1),
) -> None:
    """Build trailing features plus next-open labels and write a dataset manifest."""

    bars = validate_bars(pl.read_parquet(bars_path))
    panel = build_labelled_panel(bars, horizon_sessions=horizon_sessions)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    panel.write_parquet(output_path)
    manifest = write_manifest(manifest_path, output_path, horizon_sessions)
    typer.echo(
        f"Built {panel.height} labelled rows with {len(manifest.feature_columns)} features; "
        f"manifest: {manifest_path.resolve()}"
    )


@app.command()
def train(
    config: Path = typer.Option(..., "--config", exists=True, readable=True),
    model: str | None = typer.Option(None, "--model"),
    device: str | None = typer.Option(None, "--device"),
    precision: str | None = typer.Option(None, "--precision"),
    strategy: str | None = typer.Option(None, "--strategy"),
    profile: str = typer.Option("default", "--profile"),
) -> None:
    """Run chronological OOS predictions from a versioned panel manifest."""

    run_config = load_training_config(config)
    compute_updates = {
        key: value
        for key, value in {"device": device, "precision": precision, "strategy": strategy}.items()
        if value is not None
    }
    if compute_updates:
        run_config = run_config.model_copy(
            update={"compute": run_config.compute.model_copy(update=compute_updates)}
        )
    manifest = load_manifest(run_config.dataset.manifest)
    panel = pl.read_parquet(manifest.panel_path)
    result = run_walk_forward_training(panel, manifest, run_config, model, profile=profile)
    typer.echo(f"Completed {result.fold_count} OOS folds: {result.run_dir}")
    typer.echo(f"Metrics: {result.metrics_path}")


@app.command()
def backtest(
    predictions_path: Path = typer.Option(..., "--predictions", exists=True, readable=True),
    output_dir: Path = typer.Option(Path("runs/backtest"), "--output"),
    long_quantile: float = typer.Option(0.10, "--long-quantile", min=0.01, max=0.5),
    short_quantile: float = typer.Option(0.10, "--short-quantile", min=0.01, max=0.5),
    long_only: bool = typer.Option(False, "--long-only"),
    min_assets: int = typer.Option(10, "--min-assets", min=1),
    one_way_bps: float = typer.Option(15.0, "--one-way-bps", min=0.0),
    annual_borrow_bps: float = typer.Option(150.0, "--annual-borrow-bps", min=0.0),
) -> None:
    """Turn an OOS prediction ledger into equal-weight daily net performance."""

    predictions = pl.read_parquet(predictions_path)
    signals = generate_quantile_signals(
        predictions,
        SignalSpec(
            long_quantile=long_quantile,
            short_quantile=short_quantile,
            long_only=long_only,
            min_assets=min_assets,
        ),
    )
    targets = equal_weight_targets(signals)
    ledger = run_daily_rebalance(
        targets,
        CostSpec(one_way_bps=one_way_bps, annual_borrow_bps=annual_borrow_bps),
    )
    metrics = performance_metrics(ledger)
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    signals.write_parquet(output_dir / "signals.parquet")
    targets.write_parquet(output_dir / "target_weights.parquet")
    ledger.write_parquet(output_dir / "daily_backtest.parquet")
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    typer.echo(f"Backtest complete: {output_dir}")
    typer.echo(
        f"Net Sharpe: {metrics['sharpe']:.3f}; annual return: {metrics['annual_return']:.2%}"
    )


def _demo_bars(asset_count: int = 12, session_count: int = 420) -> pl.DataFrame:
    rng = np.random.default_rng(20260714)
    start = datetime(2020, 1, 2)
    rows: list[dict[str, object]] = []
    for asset_index in range(asset_count):
        price = 50.0 + asset_index * 5.0
        for session in range(session_count):
            timestamp = start + timedelta(days=session)
            overnight = rng.normal(0.0, 0.01)
            open_price = price * (1.0 + overnight)
            intraday = rng.normal(0.0002, 0.012)
            close = open_price * (1.0 + intraday)
            high = max(open_price, close) * (1.0 + abs(rng.normal(0.002, 0.002)))
            low = min(open_price, close) * (1.0 - abs(rng.normal(0.002, 0.002)))
            rows.append(
                {
                    "timestamp": timestamp,
                    "asset_id": f"DEMO-{asset_index:02d}",
                    "open": open_price,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": float(rng.integers(100_000, 2_000_000)),
                }
            )
            price = close
    return pl.DataFrame(rows)


@app.command()
def demo(
    output_root: Path = typer.Option(Path("runs/demo"), "--output"),
    model: str = typer.Option("ridge", "--model"),
) -> None:
    """Run a synthetic, CPU-friendly end-to-end smoke test (never a market claim)."""

    output_root = output_root.resolve()
    data_root = output_root / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    bars_path = data_root / "bars.parquet"
    panel_path = data_root / "panel.parquet"
    manifest_path = data_root / "dataset_manifest.json"
    bars = validate_bars(_demo_bars())
    bars.write_parquet(bars_path)
    panel = build_labelled_panel(bars)
    panel.write_parquet(panel_path)
    manifest = write_manifest(manifest_path, panel_path, 1)
    run_config = TrainingConfig.model_validate(
        {
            "run": {"name_prefix": "synthetic-smoke"},
            "dataset": {
                "manifest": str(manifest_path),
                "feature_set": "technical_v1",
                "task": "regression",
                "target": manifest.target_column,
            },
            "walk_forward": {
                "train_sessions": 180,
                "validation_sessions": 40,
                "test_sessions": 40,
                "step_sessions": 40,
                "embargo_sessions": 1,
            },
            "model": {"default": model},
            "artifacts": {"output_root": str(output_root / "artifacts")},
        }
    )
    result = run_walk_forward_training(panel, manifest, run_config, model, profile="synthetic-demo")
    typer.echo(f"Synthetic smoke test complete: {result.run_dir}")


if __name__ == "__main__":
    app()
