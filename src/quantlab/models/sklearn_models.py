"""Deterministic conventional-model adapters.

Optional gradient-boosting libraries are imported only when selected so the
core pipeline remains runnable with lightweight dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class SklearnModelAdapter:
    def __init__(self, name: str, task: str, params: Mapping[str, object]) -> None:
        self.name = name
        self.task = task
        self.params = dict(params)
        self.pipeline: Pipeline | None = None

    def fit(self, features: np.ndarray, target: np.ndarray) -> SklearnModelAdapter:
        self.pipeline = self._make_pipeline()
        self.pipeline.fit(features, target)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("Model must be fitted before prediction.")
        return np.asarray(self.pipeline.predict(features), dtype=float)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("Model must be fitted before prediction.")
        if not hasattr(self.pipeline, "predict_proba"):
            raise TypeError(f"{self.name} does not expose classification probabilities.")
        probabilities = self.pipeline.predict_proba(features)
        if probabilities.shape[1] != 2:
            raise ValueError("Initial classification runner supports binary targets only.")
        return np.asarray(probabilities[:, 1], dtype=float)

    def metadata(self) -> dict[str, object]:
        return {"adapter": "sklearn", "model": self.name, "task": self.task, "params": self.params}

    def _make_pipeline(self) -> Pipeline:
        estimator = self._make_estimator()
        steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
        if self.name in {"ridge", "logistic_regression"}:
            steps.append(("scaler", StandardScaler()))
        steps.append(("model", estimator))
        return Pipeline(steps)

    def _make_estimator(self) -> object:
        defaults: dict[str, object] = {"random_state": 20260714}
        defaults.update(self.params)
        if self.name == "ridge":
            if self.task != "regression":
                raise ValueError(
                    "ridge is a regression baseline; use logistic_regression for classification."
                )
            return Ridge(alpha=float(defaults.pop("alpha", 1.0)), **defaults)
        if self.name == "logistic_regression":
            if self.task != "classification":
                raise ValueError("logistic_regression requires a classification task.")
            return LogisticRegression(max_iter=int(defaults.pop("max_iter", 1_000)), **defaults)
        if self.name == "random_forest":
            defaults.setdefault("n_estimators", 300)
            defaults.setdefault("n_jobs", -1)
            return (
                RandomForestRegressor(**defaults)
                if self.task == "regression"
                else RandomForestClassifier(**defaults)
            )
        if self.name == "lightgbm":
            return self._optional_lightgbm(defaults)
        if self.name == "catboost":
            return self._optional_catboost(defaults)
        if self.name == "xgboost":
            return self._optional_xgboost(defaults)
        raise AssertionError(f"Unexpected conventional model: {self.name}")

    def _optional_lightgbm(self, defaults: dict[str, object]) -> object:
        try:
            from lightgbm import LGBMClassifier, LGBMRegressor
        except ModuleNotFoundError as error:
            raise ModuleNotFoundError("Install `quantlab[gbdt]` to use LightGBM.") from error
        defaults.setdefault("n_estimators", 300)
        defaults.setdefault("verbosity", -1)
        return (
            LGBMRegressor(**defaults) if self.task == "regression" else LGBMClassifier(**defaults)
        )

    def _optional_catboost(self, defaults: dict[str, object]) -> object:
        try:
            from catboost import CatBoostClassifier, CatBoostRegressor
        except ModuleNotFoundError as error:
            raise ModuleNotFoundError("Install `quantlab[gbdt]` to use CatBoost.") from error
        defaults.setdefault("iterations", 300)
        defaults.setdefault("verbose", False)
        return (
            CatBoostRegressor(**defaults)
            if self.task == "regression"
            else CatBoostClassifier(**defaults)
        )

    def _optional_xgboost(self, defaults: dict[str, object]) -> object:
        try:
            from xgboost import XGBClassifier, XGBRegressor
        except ModuleNotFoundError as error:
            raise ModuleNotFoundError("Install `quantlab[gbdt]` to use XGBoost.") from error
        defaults.setdefault("n_estimators", 300)
        defaults.setdefault("n_jobs", -1)
        defaults.setdefault("tree_method", "hist")
        return XGBRegressor(**defaults) if self.task == "regression" else XGBClassifier(**defaults)
