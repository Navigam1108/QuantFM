# Stage 11 — Dashboard

## Objective

Create a read-only Streamlit research console for comparing persisted experiments and inspecting their data lineage, predictions, trades, exposures, and diagnostics. The dashboard never launches hidden training or backtests.

## Views

- Experiment selector with dataset, universe, model revision, fold, cost scenario, and status.
- Equity curve, rolling risk, drawdown, and gross/net/cost decomposition.
- Prediction quality: confusion matrix/ROC for classification, IC time series and calibration for applicable tasks.
- Feature/diagnostic views, portfolio allocation, exposures, daily trades/fills, signal heatmap, and factor/sector exposure.
- Reproducibility panel: config, data/feature hashes, source revision, TabFM checkpoint/license notice, and report links.

## Implementation plan

1. Read only from MLflow/artifact store and DuckDB/Parquet views; apply server-side parameterised filters.
2. Define a dashboard query layer that returns typed view models, keeping Plotly/Streamlit components free of accounting logic.
3. Add clear warnings for prototype data, survivorship status, locked-holdout status, non-comparable experiments, missing costs, and failed reconciliations.
4. Use Plotly with consistent date/return conventions; downsample visual data only for display and retain the raw artifact link.
5. Start with the M2 vertical slice and progressively add views only when their artifact contract exists.

## Tests and acceptance criteria

- Query-layer tests enforce experiment scoping and no mutation.
- Dashboard smoke tests render empty, partial, and complete experiment states without misleading charts.
- Every displayed headline number links to its stored metric/artifact and states its scenario/period.
- UI does not imply a model has passed the research protocol merely because it has the highest charted return.

## Deliverables

Streamlit app, typed data-access layer, Plotly components, experiment comparison workflow, UI smoke tests, and deployment notes.

