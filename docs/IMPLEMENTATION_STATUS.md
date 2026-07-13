# Implementation status

## Current milestone: M2 foundation in progress

The repository now has a tested local vertical slice. It runs from a validated local OHLCV snapshot through time-safe features and next-open labels, chronological out-of-sample predictions, quantile signals, equal-weight target weights, and a daily net-of-cost performance ledger.

| Area | Status | Implemented scope |
| --- | --- | --- |
| Project tooling | Complete for the slice | Python 3.12 package, editable install, Ruff, Pytest, CLI, generated-artifact ignore rules. |
| Data pipeline | Initial | Local CSV validation and canonical Parquet snapshot; provider adapters and point-in-time universe are pending. |
| Features | Initial | Trailing daily technical, liquidity, cross-sectional, and calendar features with a future-perturbation leakage test. |
| Dataset generator | Initial | Next-open-to-future-open 1-day labels, direction labels, label-end timestamps, and JSON manifests. |
| Model zoo | Initial | Ridge, logistic regression, random forest, optional LightGBM/CatBoost/XGBoost, and optional TabFM adapter. |
| Walk-forward | Initial | Expanding/rolling session windows, validation/test separation, embargoes, immutable OOS prediction ledgers. |
| Signals/portfolio | Initial | Deterministic date-wise quantiles and equal-weight long-only / dollar-neutral long-short target weights. |
| Backtesting | Initial | Daily one-period labelled-return ledger with turnover, fixed one-way costs, and short borrow. |
| Metrics | Initial | RMSE/MAE/rank IC/ICIR and annual return, volatility, Sharpe, drawdown, turnover, cost totals. |
| Stages 10–15 | Pending | Explainability, dashboard, MLflow, FastAPI, LLM assistant, Docker/CI workflows. |

## Important limitations

The initial backtest is deliberately labelled **vectorised daily**. It is valid only for the matching next-open-to-next-open one-day target convention. It does not yet simulate partial fills, spread/impact by asset, corporate actions, delistings, financing cash, market calendars, or multi-day holdings. The full Stage 8 event-driven ledger remains a release gate for any headline claim.

Similarly, a local CSV snapshot is not a point-in-time investable universe. Results built from it are prototype results and must carry the survivorship warning required by the [research protocol](RESEARCH_PROTOCOL.md).

## Run the verified smoke test

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m quantlab.cli demo --output $env:TEMP\quantlab-demo
$predictions = Get-ChildItem -Recurse -Filter oos_predictions.parquet $env:TEMP\quantlab-demo |
  Select-Object -First 1 -ExpandProperty FullName
.\.venv\Scripts\python.exe -m quantlab.cli backtest --predictions $predictions --output $env:TEMP\quantlab-demo\backtest
```

The synthetic demo is a plumbing test only. Its return is intentionally not evidence about a trading strategy.

## GPU decision

Continue on the local RTX 4050 for the next increments: provider adapters, point-in-time data contracts, cost/fill accounting, baseline model parity, and a small TabFM smoke run. Request H100 capacity when either (a) TabFM context/batch profiling shows the 6 GiB local cap distorts the chosen research treatment, (b) multiple walk-forward folds/models must run concurrently, or (c) the predeclared benchmark requires H100-scale latency/memory measurements. Do not move to H100 merely to search more variants; the locked-holdout and research-family controls apply equally there.

