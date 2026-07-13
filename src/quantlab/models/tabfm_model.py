"""Optional Google TabFM adapter.

TabFM is zero-shot: fit prepares historical context and does not optimise model
weights. The adapter deliberately samples only training rows and records its
context policy in run metadata.
"""

from __future__ import annotations

import numpy as np


class TabFMModelAdapter:
    def __init__(self, task: str, context_max_rows: int | None, device: str | None) -> None:
        self.task = task
        self.context_max_rows = context_max_rows
        self.device = device
        self.estimator: object | None = None
        self.context_rows: int = 0

    def fit(self, features: np.ndarray, target: np.ndarray) -> TabFMModelAdapter:
        try:
            import pandas as pd
            from tabfm import TabFMClassifier, TabFMRegressor, tabfm_v1_0_0_pytorch
        except ModuleNotFoundError as error:
            raise ModuleNotFoundError(
                "Install `quantlab[tabfm]` in the CUDA-enabled environment to run Google TabFM."
            ) from error

        context_features = features
        context_target = target
        if self.context_max_rows is not None and len(features) > self.context_max_rows:
            # The runner supplies rows in chronological/asset order. Keeping the
            # most-recent train rows is deterministic and cannot read test data.
            context_features = features[-self.context_max_rows :]
            context_target = target[-self.context_max_rows :]
        self.context_rows = len(context_features)
        x_context = pd.DataFrame(context_features)
        if self.task == "regression":
            model = tabfm_v1_0_0_pytorch.load(model_type="regression", device=self.device)
            self.estimator = TabFMRegressor(model=model).fit(x_context, context_target)
        else:
            model = tabfm_v1_0_0_pytorch.load(model_type="classification", device=self.device)
            self.estimator = TabFMClassifier(model=model).fit(x_context, context_target)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("TabFM context must be prepared before prediction.")
        import pandas as pd

        return np.asarray(self.estimator.predict(pd.DataFrame(features)), dtype=float)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("TabFM context must be prepared before prediction.")
        import pandas as pd

        probabilities = self.estimator.predict_proba(pd.DataFrame(features))
        return np.asarray(probabilities[:, 1], dtype=float)

    def metadata(self) -> dict[str, object]:
        return {
            "adapter": "tabfm",
            "task": self.task,
            "checkpoint": "google/tabfm-1.0.0-pytorch",
            "context_policy": "most_recent_training_rows",
            "context_max_rows": self.context_max_rows,
            "context_rows": self.context_rows,
            "device": self.device,
        }
