# Implementation plan

## Delivery sequence

```mermaid
flowchart TD
  P1["1 Data"] --> P2["2 Features"] --> P3["3 Datasets"] --> P4["4 Models"]
  P3 --> P5["5 Walk-forward"]
  P4 --> P5
  P5 --> P6["6 Signals"] --> P7["7 Portfolio"] --> P8["8 Backtest"] --> P9["9 Metrics"]
  P4 --> P10["10 Explainability"]
  P9 --> P11["11 Dashboard"]
  P1 --> P12["12 MLflow"]
  P5 --> P12
  P9 --> P13["13 API"]
  P9 --> P14["14 Research assistant"]
  P1 --> P15["15 CI/CD"]
```

Build a thin vertical slice first: one provider, one liquid universe, daily bars, a small feature set, one target, one baseline, one walk-forward fold, equal weights, a base-cost backtest, and one report. Extend only after the slice passes its tests. This prevents an attractive dashboard from hiding an invalid data or execution layer.

## Cross-stage interface contracts

| Producer | Contract | Consumer |
| --- | --- | --- |
| Data | `bars`, `universe_membership`, `corporate_actions`, and manifest in Parquet/DuckDB | Features, datasets, backtest |
| Features | `(timestamp, asset_id)` keyed values plus `available_at`, version, and warm-up metadata | Dataset builder |
| Datasets | immutable fold-aware `X`, `y`, row IDs, split labels, feature schema | Models, validation |
| Models | `fit`, `predict`, `predict_proba`/scores, serialisation, metadata | Validation |
| Validation | out-of-sample prediction ledger with model/fold provenance | Signals |
| Signals | target score/rank and tradability flags by decision date | Portfolio |
| Portfolio | target weights plus constraint diagnostics | Backtest |
| Backtest | orders, fills, holdings, P&L, cost and exposure ledgers | Metrics/reporting |

## Milestones

| Milestone | Included stages | Definition of done |
| --- | --- | --- |
| M0: foundations | 1, 12, 15 skeleton | Project installs, configuration validates, tests and lint run in CI. |
| M1: valid prediction | 1–5 | One data snapshot yields an OOS prediction ledger with leakage tests. |
| M2: investable result | 6–9 | OOS predictions produce reconciled, costed, comparable portfolios and reports. |
| M3: research platform | 10–14 | Diagnostics, UI/API, tracking, and grounded summaries work from persisted artifacts. |

## Engineering conventions

- Python 3.12; `src/quantlab/` package layout, typed public interfaces, Ruff formatting/linting, Pytest, and Pydantic configuration.
- Polars for data transformations, DuckDB/Parquet for analytic storage, NumPy/SciPy for numerics, and pandas only at third-party model boundaries if required.
- Every command accepts a resolved YAML config and writes outputs under a unique experiment ID. Paths, timestamps, and hashes are part of the run manifest.
- Keep raw data, credentials, generated artifacts, MLflow stores, and model weights out of Git. Commit schemas, test fixtures, small synthetic fixtures, and example configs.
- Prefer deterministic CPU tests. Pin dependency versions and test the optional GPU/TabFM path separately.

## Stage gates

No stage may be called complete by a demo alone. Each [stage README](stages/README.md) defines its interfaces, tests, risks, and acceptance criteria. Later-stage work can use mock inputs, but headline research is blocked until all upstream gates are satisfied.

