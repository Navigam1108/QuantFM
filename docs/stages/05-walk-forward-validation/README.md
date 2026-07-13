# Stage 05 — Walk-forward validation

## Objective

Generate an append-only, chronological out-of-sample prediction ledger. This is the boundary between model development and investable simulation.

## Fold design

Support expanding and rolling training windows, monthly/quarterly/annual retraining checkpoints, distinct validation and test windows, purging, embargoes, and a final locked holdout. Example: train 2010–2017, validate 2018, test 2019; advance one year; reserve 2024–2025 before any model-selection decision. A 5-session label horizon requires at least a five-session embargo after a boundary.

## Implementation plan

1. Define `WalkForwardSpec` with window type, dates, retrain cadence, horizon, purge/embargo, context policy, and locked-period flag.
2. Build folds from trading sessions—not calendar day counts—and fail when chronology, overlap, or coverage constraints are invalid.
3. For each fold, fit feature preprocessing and conventional models on training only; tune on validation; freeze selected parameters; predict only the test slice. Construct TabFM context from training rows only.
4. Emit immutable per-fold prediction ledgers before any signal/portfolio layer. Include true targets only in a protected evaluation field, never in the signal interface.
5. Concatenate OOS predictions only after verifying date uniqueness and fold lineage. Keep validation predictions separately to prevent accidental inclusion in headline metrics.

## Tests

- Temporal property tests: max train timestamp < min validation timestamp < min test timestamp after purging.
- Overlapping-label, embargo, empty-fold, and exchange-holiday fixtures.
- Sentinel future feature/target test ensuring no future value affects an earlier OOS score.
- Rerun/resume test: completed fold outputs are checksum-verified and never recomputed with different inputs.

## Acceptance criteria

- One command runs all folds from a resolved configuration and yields a complete OOS ledger plus fold manifest.
- No OOS row appears twice; no fold is allowed to use the locked holdout for selection.
- Model comparison tables use identical OOS rows or explicitly report coverage differences.
- The ledger is sufficient for a backtest without reloading model objects or training data.

## Deliverables

Fold generator, runner/orchestrator, purge/embargo logic, prediction-ledger schema, resume support, comparison report, and leakage tests.

