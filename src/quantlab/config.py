"""Validated configuration for reproducible walk-forward model runs."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunConfig(StrictModel):
    name_prefix: str = "quantlab"
    seed: int = 20260714


class DatasetConfig(StrictModel):
    manifest: Path
    feature_set: str
    task: Literal["regression", "classification"]
    target: str


class WalkForwardConfig(StrictModel):
    train_sessions: PositiveInt = 756
    validation_sessions: PositiveInt = 126
    test_sessions: PositiveInt = 126
    step_sessions: PositiveInt = 126
    expanding: bool = True
    embargo_sessions: int = 1
    locked_holdout: bool = True


class TabFMConfig(StrictModel):
    context_max_rows: PositiveInt = 1024
    inference_batch_rows: PositiveInt = 256


class TreeModelsConfig(StrictModel):
    max_parallel_trials: PositiveInt = 1


class ModelConfig(StrictModel):
    default: str = "ridge"
    params: dict[str, object] = Field(default_factory=dict)
    tabfm: TabFMConfig = Field(default_factory=TabFMConfig)
    tree_models: TreeModelsConfig = Field(default_factory=TreeModelsConfig)


class ComputeConfig(StrictModel):
    device: str = "cpu"
    precision: Literal["fp32", "fp16", "bf16"] = "fp32"
    strategy: Literal["single_gpu", "ddp", "cpu"] = "cpu"
    dataloader_workers: int = 0
    gradient_accumulation_steps: PositiveInt = 1
    fail_on_cuda_oom: bool = True


class ArtifactsConfig(StrictModel):
    output_root: Path = Path("runs")
    mlflow_experiment: str = "quantlab-local"


class TrainingConfig(StrictModel):
    run: RunConfig = Field(default_factory=RunConfig)
    dataset: DatasetConfig
    walk_forward: WalkForwardConfig = Field(default_factory=WalkForwardConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    compute: ComputeConfig = Field(default_factory=ComputeConfig)
    artifacts: ArtifactsConfig = Field(default_factory=ArtifactsConfig)


def load_training_config(path: Path) -> TrainingConfig:
    """Read a YAML config and resolve project-relative artifact paths."""

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Training configuration {path} must contain a YAML mapping.")
    config = TrainingConfig.model_validate(raw)
    return config.model_copy(
        update={
            "dataset": config.dataset.model_copy(
                update={"manifest": config.dataset.manifest.expanduser().resolve()}
            ),
            "artifacts": config.artifacts.model_copy(
                update={"output_root": config.artifacts.output_root.expanduser().resolve()}
            ),
        }
    )
