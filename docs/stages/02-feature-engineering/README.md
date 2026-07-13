# Stage 02 — Feature engineering

## Objective

Produce a versioned, time-safe feature panel of roughly 50–80 auditable features. The feature layer must answer: “what could this feature have known at this timestamp?”

## Feature families

| Family | Initial features |
| --- | --- |
| Price/return | simple and log returns, gap, rolling 1/5/21/63-day returns, distance to highs/lows |
| Trend | SMA/EMA ratios and slopes, VWAP deviation (only with intraday data), MACD components |
| Momentum | RSI, stochastic-style bounded momentum, reversal windows |
| Volatility | ATR, realised rolling standard deviation, range, downside volatility, beta |
| Liquidity | dollar volume, volume ratio, Amihud-style illiquidity proxy, zero-volume flags |
| Cross-sectional | date-wise ranks, robust z-scores, sector-relative ranks, percentiles |
| Calendar | day-of-week, month, quarter, month-end and holiday-distance flags |

## Implementation plan

1. Create a declarative feature registry: name, version, inputs, lookback, transform, availability lag, cross-sectional group, warm-up, and null policy.
2. Implement Polars expressions/window operations keyed by `(asset_id, session)`; make all rolling windows trailing-only and make shift direction explicit.
3. Compute per-asset features before cross-sectional transforms. Cross-sectional normalisation must use same-date eligible assets only and exclude unavailable/suspended names.
4. Generate feature metadata and a data dictionary with formula, units, expected range, missingness, and source columns.
5. Persist features partitioned by date and version; compare schema fingerprints before reusing a cache.
6. Add an optional feature-set selector in configuration. The primary benchmark begins with a small core set before expanding the research family.

## Time-safety rules

Close-derived features are available only after the close and cannot create same-close fills by default. Intraday VWAP is unavailable for a daily bar until the completed session. Sector and fundamental data require a point-in-time effective timestamp. A transform fitted across dates—imputation, winsorisation bounds, PCA, or scaling—must be fit within each training fold, not in the global feature table.

## Tests

- Hand-calculated fixtures for RSI, MACD, ATR, rolling returns, and warm-up behaviour.
- “Future perturbation” test: alter future bars and assert historical feature values do not change.
- Cross-sectional rank/z-score tests for ties, missing data, and eligible-universe filtering.
- Property tests for finite outputs, key uniqueness, stable schemas, and no shifted future values.

## Acceptance criteria

- Every feature has a registry entry and availability rule.
- A feature table joins one-to-one to bars by `(asset_id, timestamp)` and has a generated data dictionary.
- Leakage fixtures pass and missing/warm-up values are explicit rather than forward-filled without policy.
- Feature versions and input snapshot hashes appear in downstream dataset manifests.

## Deliverables

Feature registry, Polars implementations, metadata/data-dictionary generator, versioned feature store, configuration presets, fixtures, and tests.

