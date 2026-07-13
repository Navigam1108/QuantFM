"""Shared model adapter protocol."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class ModelAdapter(Protocol):
    """Small, serialisable model contract used by the walk-forward runner."""

    def fit(self, features: np.ndarray, target: np.ndarray) -> ModelAdapter: ...

    def predict(self, features: np.ndarray) -> np.ndarray: ...

    def predict_proba(self, features: np.ndarray) -> np.ndarray: ...

    def metadata(self) -> dict[str, object]: ...
