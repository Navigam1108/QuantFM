# Stage 04 — Model zoo

## Objective

Implement fair, serialisable model adapters for TabFM and conventional tabular learners. The model layer predicts scores; it must not decide portfolio weights or hide data transformations.

## Models and modes

| Model | Initial tasks | Notes |
| --- | --- | --- |
| Google TabFM | regression, direction classification | Zero-shot context model; record checkpoint, context selection, backend, device, and latency. |
| LightGBM | regression, classification, ranking | Primary gradient-boosted baseline; tune only inside validation. |
| CatBoost | regression, classification, ranking where supported | Native categorical handling; fix seeds and ordered-boosting policy. |
| XGBoost | regression, classification, ranking | Matched search budget and categorical policy. |
| Random forest | regression, classification | Low-complexity nonlinear baseline. |
| Ridge / logistic regression | regression / classification | Transparent regularised baseline. |

## Unified interface

Adapters expose `fit(train, validation=None)`, `predict(X)`, `predict_proba(X)` when applicable, `save(path)`, `load(path)`, and `metadata()`. `metadata()` includes resolved hyperparameters, schema fingerprint, feature ordering, preprocessing artifacts, random state, package/model revision, runtime, and training/context row counts. Ranking adapters additionally declare date group sizes.

## Implementation plan

1. Define typed task, prediction, and model-artifact protocols; validate the feature schema at fit and inference.
2. Keep preprocessing fold-local. Tree adapters can use native missing/categorical support where appropriate; linear models receive a fitted encoder/scaler pipeline saved with the model.
3. Wrap TabFM's published PyTorch or JAX backend behind the same protocol. Its `fit()` prepares input preprocessing and retains historical context; it is not gradient training. Limit and deterministically sample/select context only from the train slice when resource limits require it.
4. Make hyperparameter spaces declarative and give each conventional model comparable validation search budgets. Save every trial, not just the winner.
5. Return a standard prediction ledger keyed by original row IDs with raw score, probability (where applicable), model ID, fold ID, and timestamp.

## TabFM controls

Pin the official checkpoint revision and package version. Run the documented zero-shot configuration as the primary TabFM treatment. Treat feature crosses, SVD features, ensembles, calibration, and context subsampling as separate named variants, selected on validation only. The weights are non-commercial; CI must not download them by default and the service must enforce the research-only deployment policy.

Use the hardware profiles in [GPU training profiles](../../GPU_TRAINING.md): the local RTX 4050 launcher is deliberately context-limited, while the H100 launcher uses BF16 and supports opt-in distributed adapters. TabFM itself is zero-shot/context inference, so multi-GPU data parallelism must not be assumed beneficial; distribute independent folds first.

## Tests and acceptance criteria

- Smoke-test every adapter on a deterministic synthetic panel; save/load predictions must match within tolerance.
- Schema/order mismatch, unseen categories, missing values, class imbalance, and single-class fold tests must fail clearly or follow documented fallback policy.
- TabFM test is optional/marked, uses a pinned tiny fixture or mock, and verifies no context row is from validation/test.
- Given the same data/config/seed, conventional adapters reproduce predictions; runtime and artifact metadata are recorded for all adapters.

## Deliverables

Model protocols, adapters, tuning specs, artifact store, TabFM integration guide, benchmark fixture, and parity tests.
