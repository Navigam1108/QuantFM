#!/usr/bin/env python3
"""Verify that Google TabFM loads and predicts on a CUDA device.

This is intentionally a small synthetic diagnostic. It records download/load
and inference timings plus peak allocated CUDA memory; it is not a benchmark or
an alpha experiment.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--context-rows", type=int, default=256)
    parser.add_argument("--test-rows", type=int, default=32)
    parser.add_argument("--features", type=int, default=24)
    parser.add_argument("--n-estimators", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("artifacts/tabfm-gpu-smoke.json"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if min(args.context_rows, args.test_rows, args.features, args.n_estimators) < 1:
        raise ValueError("All row, feature, and estimator counts must be positive.")

    # Xet has stalled on some desktop environments. This only affects model
    # retrieval; inference uses the downloaded files exactly as published.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    import pandas as pd
    import torch
    from tabfm import TabFMRegressor, tabfm_v1_0_0_pytorch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available to PyTorch in this environment.")
    device = torch.device(args.device)
    torch.cuda.empty_cache()
    # This smoke script targets the selected current CUDA device. Omitting an
    # explicit index works across the supported PyTorch CUDA builds on Windows.
    torch.cuda.reset_peak_memory_stats()

    rng = np.random.default_rng(20260714)
    train_x = pd.DataFrame(rng.normal(size=(args.context_rows, args.features)))
    train_y = rng.normal(size=args.context_rows)
    test_x = pd.DataFrame(rng.normal(size=(args.test_rows, args.features)))

    load_started = time.perf_counter()
    model = tabfm_v1_0_0_pytorch.load(model_type="regression", device=args.device)
    load_seconds = time.perf_counter() - load_started

    infer_started = time.perf_counter()
    estimator = TabFMRegressor(
        model=model,
        n_estimators=args.n_estimators,
        max_num_rows=args.context_rows,
        random_state=20260714,
        verbose=False,
    ).fit(train_x, train_y)
    prediction = estimator.predict(test_x)
    torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - infer_started

    result = {
        "model": "google/tabfm-1.0.0-pytorch",
        "device": args.device,
        "device_name": torch.cuda.get_device_name(device),
        "context_rows": args.context_rows,
        "test_rows": args.test_rows,
        "features": args.features,
        "n_estimators": args.n_estimators,
        "load_seconds": round(load_seconds, 3),
        "fit_predict_seconds": round(inference_seconds, 3),
        "peak_cuda_memory_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "prediction_count": int(len(prediction)),
        "prediction_is_finite": bool(np.isfinite(prediction).all()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
