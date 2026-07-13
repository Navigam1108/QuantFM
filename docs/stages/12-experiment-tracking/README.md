# Stage 12 — Experiment tracking

## Objective

Make every result reproducible and comparable by recording its full lineage in MLflow and immutable artifacts. An experiment ID is evidence, not merely a convenient label.

## Minimum run record

| Field | Examples |
| --- | --- |
| Identity | experiment ID, parent/child run, timestamp, user/CI actor, source revision |
| Data | raw snapshot manifest, universe and corporate-action versions, row counts, coverage |
| Features/dataset | feature registry version/hash, target/timing, split IDs, eligibility counts |
| Model | adapter, model/checkpoint/package revision, hyperparameters, TabFM context policy, seeds, device/runtime |
| Portfolio/backtest | signal and portfolio specs, execution model, costs, borrow, benchmark |
| Outcomes | per-fold and aggregate metrics, confidence intervals, reconciliation status, artifact URIs |

## Implementation plan

1. Configure local file-backed MLflow for development and a pluggable database/object-store backend for shared deployments. Keep credentials outside configs/artifacts.
2. Create a `RunContext` that resolves configuration once, validates it, hashes all inputs, creates nested runs for fold/trial stages, and logs artifacts atomically.
3. Log parameter values, tags, and metrics consistently; large ledgers live as versioned Parquet artifacts and are referenced, not duplicated as tracking parameters.
4. Add dataset/model registration only after provenance and validation are complete. Register a model as “research candidate,” never “production,” by default.
5. Build comparison queries that reject runs with different universe, horizon, execution, or cost definitions unless the UI explicitly presents them as non-comparable.

## Tests

- Local tracking integration test validates parent/child lineage, artifact hash, config round-trip, and resume semantics.
- Secret-scanning and path-policy tests ensure raw credentials/private data are not logged.
- Metric namespace/type tests prevent collision between gross/net or validation/test values.
- Comparison test catches mismatched data and cost scenarios.

## Acceptance criteria

- A report can be regenerated from its MLflow run without an implicit local state.
- Every headline figure and table has an experiment ID and artifact hash.
- Failed/restarted runs preserve failure reason and do not overwrite a successful run.

## Deliverables

MLflow configuration, `RunContext`, lineage schemas, artifact conventions, comparison tooling, retention policy, and integration tests.

