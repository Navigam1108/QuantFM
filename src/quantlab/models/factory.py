"""Conventional-model and optional TabFM adapter factory."""

from __future__ import annotations

from collections.abc import Mapping

from quantlab.models.sklearn_models import SklearnModelAdapter
from quantlab.models.tabfm_model import TabFMModelAdapter

SUPPORTED_MODELS = frozenset(
    {"ridge", "logistic_regression", "random_forest", "lightgbm", "catboost", "xgboost", "tabfm"}
)


def create_model(
    name: str,
    task: str,
    params: Mapping[str, object] | None = None,
    *,
    context_max_rows: int | None = None,
    device: str | None = None,
) -> SklearnModelAdapter | TabFMModelAdapter:
    """Create an adapter without exposing third-party APIs to the runner."""

    normalised = name.lower()
    if normalised not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model {name!r}; supported models: {sorted(SUPPORTED_MODELS)}"
        )
    if task not in {"regression", "classification"}:
        raise ValueError("Initial model adapters support regression and classification tasks.")
    if normalised == "tabfm":
        return TabFMModelAdapter(task=task, context_max_rows=context_max_rows, device=device)
    return SklearnModelAdapter(name=normalised, task=task, params=dict(params or {}))
