# Stage 03 — Dataset generator

## Objective

Turn versioned features and market data into immutable, fold-aware panels for regression, classification, and ranking without breaking the decision/execution timing contract.

## Dataset contract

Each row has `row_id`, `decision_timestamp`, `asset_id`, `feature_set_version`, `universe_version`, `available_at`, `tradable`, target columns, and optional group metadata (sector, country, liquidity bucket). `X` never includes identifiers, future labels, post-decision flags, or globally fitted transforms. Persist a manifest that names all source snapshots and split parameters.

## Targets

- **Regression:** forward 1-day and 5-day return, preferably excess/residual return as a predeclared alternative.
- **Classification:** forward return direction, with an optional neutral band to reduce label noise.
- **Ranking:** date-grouped future return or residual return for cross-sectional learning.

Targets are calculated from documented executable prices. When 5-day labels overlap, retain label-end timestamps so the splitter can purge and embargo correctly. Delisting returns and trading halts must have defined outcomes; do not simply discard adverse labels.

## Implementation plan

1. Implement a `DatasetSpec` covering universe, feature version, horizon, target formula, trade timing, missing-data policy, and task.
2. Build labels before splitting, then enforce target-end boundaries in the splitter rather than filtering blindly.
3. Perform eligibility filters as-of the decision timestamp: price/liquidity thresholds, minimum history, active membership, and feature completeness. Record counts at each filter.
4. Provide task adapters for regression, binary/multiclass classification, and ranking groups. Make class thresholds a configuration item selected only on validation data.
5. Materialise per-fold training/validation/test row IDs and optionally feature matrices. Persist a compact prediction-key table even when matrices are rebuilt on demand.

## Tests

- Toy-price fixtures that verify target arithmetic for each timing convention.
- Boundary tests proving labels cannot cross a split without purging/embargo.
- As-of eligibility test for entry, exit, suspension, and delisting dates.
- Leakage test ensuring target, future timestamps, and identifiers are absent from `X`.
- Determinism tests for row order, manifests, task conversion, and group sizes.

## Acceptance criteria

- A config produces a manifest-backed panel and exact fold membership with no random split.
- Any row can be traced from feature values to raw data and label price points.
- The generator fails closed when label timing, feature availability, or universe history is ambiguous.

## Deliverables

`DatasetSpec`, target builders, eligibility engine, purged-split integration, Parquet manifests, synthetic fixtures, and data-contract tests.

