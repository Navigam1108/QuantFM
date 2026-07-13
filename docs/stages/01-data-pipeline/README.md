# Stage 01 — Data pipeline

## Objective

Create a provider-agnostic, reproducible, point-in-time-aware market-data layer that turns raw downloads into validated daily OHLCV panels. This stage is the hard gate for credible backtests: later code must never silently refetch or overwrite history.

## Scope and interfaces

- Adapters: Yahoo Finance, Polygon, Alpha Vantage, Binance, and local Kaggle extracts.
- Canonical bar schema: `asset_id`, `symbol`, `exchange`, `timestamp`, `open`, `high`, `low`, `close`, `adj_close`, `volume`, `currency`, `source`, `retrieved_at`, `available_at`.
- Supporting schemas: security master/identifier history, universe membership intervals, corporate actions, trading calendar, delisting events, and a dataset manifest.
- Storage: compressed raw provider payloads under `data/raw/`; cleaned partitioned Parquet under `data/processed/`; DuckDB catalog and computed cache under `data/cache/`.

## Implementation plan

1. Define Pydantic request/response contracts and a `MarketDataProvider` protocol; providers return raw data plus explicit provenance rather than provider-specific DataFrames leaking across the application.
2. Add a security master with stable `asset_id`; symbols are effective-dated aliases, not primary keys.
3. Persist raw responses before parsing. Record request, provider, retrieval UTC timestamp, coverage, response checksum, source revision, and license metadata in a manifest.
4. Normalise time zones, sessions, currency, schema types, and split/dividend adjustment flags. Preserve unadjusted OHLCV beside adjustment factors; never manufacture an adjusted open/high/low without recording the method.
5. Apply validation: unique asset/session keys; `low <= min(open, close) <= max(open, close) <= high`; non-negative volume; valid session; plausible return and volume outlier flags; duplicate/gap reports.
6. Materialise deterministic snapshots from manifests. Build a point-in-time universe interface even if the first public-data adapter cannot supply historical constituents.

## Data policy

Yahoo/Alpha Vantage/Binance are suitable for development and smoke tests. Polygon or a licensed institutional source may improve coverage, but provider availability alone does not solve survivorship bias. The headline experiment is blocked until membership and delisting history are present. Every prototype report must state the universe construction and adjustment policy.

## Tests

- Contract tests for every provider using recorded fixtures; network calls are prohibited in unit tests.
- Schema, session-calendar, bar-invariant, duplicate, and idempotent-cache tests.
- Corporate-action fixture tests for a split, cash dividend, ticker change, and delisting.
- Snapshot reproducibility test: the same manifest produces the same Parquet/DuckDB hashes.
- Negative tests for stale data, bad ticks, provider schema drift, and a current-only universe.

## Acceptance criteria

- A command builds a versioned daily-bar snapshot and a machine-readable quality report from config alone.
- The snapshot contains lineage for every row and rejects unresolved symbol mappings.
- Cleaning never changes raw data and reports, rather than silently drops, invalid observations.
- Historical universe coverage is either complete enough for the intended claim or the output is automatically labelled prototype.

## Deliverables

`src/quantlab/data/`, provider adapters, schemas, manifest writer, DuckDB catalog, example configs, fixture data, quality report, and tests.

