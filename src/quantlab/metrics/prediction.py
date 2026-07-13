"""Pure metrics computed from the out-of-sample prediction ledger."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, roc_auc_score


def _daily_rank_ic(predictions: pl.DataFrame) -> list[float]:
    values: list[float] = []
    for group in predictions.partition_by("decision_timestamp", maintain_order=True):
        if group.height < 2:
            continue
        result = spearmanr(group["target"].to_numpy(), group["prediction"].to_numpy())
        if not math.isnan(result.statistic):
            values.append(float(result.statistic))
    return values


def regression_metrics(predictions: pl.DataFrame) -> dict[str, float | int]:
    """Return OOS regression metrics including date-wise rank IC/ICIR."""

    target = predictions["target"].to_numpy()
    predicted = predictions["prediction"].to_numpy()
    rank_ics = _daily_rank_ic(predictions)
    ic_mean = float(np.mean(rank_ics)) if rank_ics else float("nan")
    ic_std = float(np.std(rank_ics, ddof=1)) if len(rank_ics) > 1 else float("nan")
    return {
        "rows": predictions.height,
        "mae": float(mean_absolute_error(target, predicted)),
        "rmse": float(mean_squared_error(target, predicted) ** 0.5),
        "rank_ic_mean": ic_mean,
        "rank_icir": float(ic_mean / ic_std) if ic_std and not math.isnan(ic_std) else float("nan"),
        "rank_ic_days": len(rank_ics),
    }


def classification_metrics(predictions: pl.DataFrame) -> dict[str, float | int]:
    """Return OOS binary-classification metrics from probability predictions."""

    target = predictions["target"].to_numpy()
    probability = predictions["prediction"].to_numpy()
    metrics: dict[str, float | int] = {
        "rows": predictions.height,
        "accuracy": float(accuracy_score(target, probability >= 0.5)),
    }
    if len(np.unique(target)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(target, probability))
    return metrics
