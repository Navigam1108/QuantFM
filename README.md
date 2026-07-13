# QuantLab

> A reproducible research platform for testing whether tabular foundation models generate investable equity alpha under walk-forward validation and realistic trading frictions.

## Research question

**Can Google TabFM generate robust alpha signals that outperform traditional machine-learning models under realistic walk-forward backtesting and transaction-cost assumptions?**

QuantLab is built to answer that question falsifiably. It does not treat a high random-split score, a gross return, or a single backtest as evidence of alpha. Every candidate must be evaluated on a point-in-time investable universe, chronological out-of-sample predictions, a locked final holdout, and net-of-cost portfolio results.

The project is for research and education only—not investment advice or a live-trading system. Google publishes TabFM weights under a non-commercial license; keep all TabFM work in a non-commercial research environment unless the license changes or permission is obtained. See the [TabFM model card](https://huggingface.co/google/tabfm-1.0.0-pytorch) and [official repository](https://github.com/google-research/tabfm).

## What success means

A model is a credible winner only when it:

1. uses exactly the information available at the decision timestamp;
2. beats a simple equal-weight benchmark and matched traditional ML baselines **net** of costs on the locked test period;
3. retains the result across rebalances, cost scenarios, and market regimes;
4. has positive cross-sectional signal quality (rank IC / ICIR) before portfolio construction; and
5. survives uncertainty checks, not merely a best-run comparison.

The preregistered thresholds and statistical tests live in [docs/RESEARCH_PROTOCOL.md](docs/RESEARCH_PROTOCOL.md). No conclusion is implied until the experiment is run.

## Platform capabilities

- Provider-agnostic OHLCV ingestion with immutable raw data and DuckDB/Parquet caches.
- Time-safe technical, liquidity, cross-sectional, and calendar features.
- Cross-sectional regression, classification, and ranking datasets for 1-day and 5-day horizons.
- A uniform model interface for TabFM, LightGBM, CatBoost, XGBoost, random forest, and logistic regression.
- Expanding or rolling walk-forward evaluation with purging and embargoes.
- Long-only, long-short, and market-neutral portfolio construction with capacity-aware constraints.
- Execution-aware backtests with commissions, spread/slippage, borrow costs, turnover, and position limits.
- Performance, risk, calibration, factor, and statistical-significance reporting.
- MLflow experiment lineage, FastAPI endpoints, Streamlit/Plotly dashboards, Docker, and CI.

## Architecture

```mermaid
flowchart LR
  A["Raw providers"] --> B["Validated OHLCV + PIT universe"]
  B --> C["Versioned features"]
  C --> D["Time-safe labelled panels"]
  D --> E["Walk-forward model runs"]
  E --> F["Cross-sectional signals"]
  F --> G["Constrained portfolios"]
  G --> H["Cost-aware backtests"]
  H --> I["Metrics, reports, MLflow"]
  I --> J["API + dashboard"]
```

## Repository layout

```text
quantlab/
├── data/                 # raw, processed, and cache locations (not source-controlled)
├── datasets/             # panel and label builders
├── features/             # feature definitions and metadata
├── models/               # tabfm, xgboost, lightgbm, catboost adapters
├── signals/              # prediction-to-signal transforms
├── portfolio/            # weighting and constraints
├── backtest/             # execution and accounting
├── metrics/              # risk, significance, and diagnostics
├── api/                  # FastAPI service
├── dashboard/            # Streamlit application
├── configs/              # versioned experiment configuration
├── tests/                # unit, integration, and leakage tests
├── docs/                 # research protocol and implementation stages
└── notebooks/            # exploratory work; conclusions move into docs/tests
```

The repository starts documentation-first. Implementation must follow the stage gates below; a notebook is never the only artifact supporting a reported result.

## Implementation roadmap

| Stage | Focus | Completion gate |
| --- | --- | --- |
| 1 | Data pipeline | Reproducible, adjusted, point-in-time-ready OHLCV panels |
| 2 | Features | Feature registry with availability timestamps and leakage tests |
| 3 | Datasets | Labelled panel contracts and purged splits |
| 4 | Model zoo | Interchangeable, deterministic model adapters |
| 5 | Walk-forward validation | Frozen OOS prediction ledger |
| 6 | Signals | Auditable ranks, thresholds, and neutrality controls |
| 7 | Portfolio construction | Constraint-respecting target weights |
| 8 | Backtesting | Execution timing and friction reconciliation |
| 9 | Metrics | Economic, predictive, and uncertainty reports |
| 10 | Explainability | Stable, OOS-only diagnostics |
| 11 | Dashboard | Read-only experiment exploration |
| 12 | Experiment tracking | Reproducible MLflow lineage |
| 13 | FastAPI | Validated, asynchronous research endpoints |
| 14 | LLM assistant | Grounded research summaries with no unsupported claims |
| 15 | CI/CD | Tested, containerised, reproducible releases |

Detailed plans and acceptance criteria are in [docs/stages](docs/stages/README.md). The dependency-aware delivery plan is [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md).

## Recommended first benchmark

Start narrow: US liquid equities, daily data, a point-in-time universe, 2010–2025 (or the longest clean history available), next-day cross-sectional residual return prediction, weekly long-short rebalancing, and equal-weight portfolios. Compare TabFM zero-shot regression and direction classification against tuned LightGBM, CatBoost, XGBoost, logistic regression, and random forest under the same information set and portfolio rules.

Do not use a current ticker list as historical membership, raw close prices across corporate actions, or random train/test splits for the headline experiment. If point-in-time membership/delisting coverage is unavailable, label all results **prototype / survivorship-biased**.

## TabFM integration notes

TabFM is a zero-shot in-context tabular model: `fit()` prepares the supplied context rather than optimising model weights. It supports mixed numeric/categorical columns, regression, and up to ten classes. Its published model card also notes that memory scales with context rows and that behaviour may degrade above roughly 500 features. QuantLab therefore records context-selection policy, feature count, model revision, device, and inference latency for every TabFM run. [Official details](https://github.com/google-research/tabfm).

## Documentation map

- [Research protocol](docs/RESEARCH_PROTOCOL.md) — hypothesis, anti-leakage rules, cost model, and decision policy.
- [Implementation plan](docs/IMPLEMENTATION_PLAN.md) — milestone ordering, interfaces, and definition of done.
- [Stage index](docs/stages/README.md) — one README per delivery stage.
- [GPU training profiles](docs/GPU_TRAINING.md) — verified RTX 4050 local launcher and H100/Slurm launchers.
- [H100 runbook](docs/H100_RUNBOOK.md) — remote setup, artifact transfer, time-boxed run order, and size budget.
- [Implementation status](docs/IMPLEMENTATION_STATUS.md) — current code coverage, limitations, and next GPU decision gate.

## Quick start

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m quantlab.cli demo --output $env:TEMP\quantlab-demo
```

For a CUDA-enabled TabFM smoke run, install `.[tabfm]` in a CUDA-enabled Python environment after completing the base setup. The smoke demo is synthetic plumbing validation, never an alpha result.

## GitHub readiness

The repository includes a local Git ignore policy, Apache-2.0 license, contribution/security guidance, and a GitHub Actions test workflow. Initialise and commit locally, then create an empty GitHub repository and add it as `origin`; do not upload `.venv`, data snapshots, artifacts, secrets, or model caches.

## Status

**Foundational implementation in progress.** The current vertical slice supports local OHLCV ingestion, time-safe panels, purged walk-forward OOS prediction ledgers, baseline models, quantile signals, equal-weight portfolios, and a clearly labelled daily vectorised cost/borrow backtest. See [implementation status](docs/IMPLEMENTATION_STATUS.md) for hard limitations before interpreting a result.
