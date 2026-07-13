# Stage 09 — Metrics

## Objective

Measure prediction quality, economic performance, risk, implementation burden, and uncertainty from persisted ledgers. Metrics are pure functions: no model training, data fetching, or selection logic.

## Required reports

| Category | Core measures |
| --- | --- |
| Return/risk | cumulative and annual return, volatility, Sharpe, Sortino, Calmar, max drawdown, drawdown duration |
| Relative performance | active return, tracking error, information ratio, beta/alpha against a declared benchmark |
| Signal quality | Pearson/Spearman IC, rank IC, ICIR, hit rate, calibration, directional accuracy, ROC/AUC where relevant |
| Trading | gross/net exposure, long/short exposure, turnover, holdings, concentration, participation, costs by component |
| Robustness | fold/regime/sector/liquidity slices, block-bootstrap confidence intervals, cost and rebalance sensitivities |

## Implementation plan

1. Define annualisation/session conventions once and reuse them; metrics must know whether returns are daily trading-session returns and whether cash is included.
2. Compute both gross and net performance, then decompose net difference into fees, spread, impact, and borrow. Never annualise a return series with missing sessions without an explicit policy.
3. Calculate IC date-wise on OOS predictions before and after tradability filters; aggregate with a reported weighting convention.
4. Calculate metrics per fold and on concatenated OOS returns, then report both. A high concatenated Sharpe driven by one long period must be visible in fold tables.
5. Implement stationary/moving block bootstrap intervals for autocorrelated daily returns and a significance module that records the research family for deflated-Sharpe or reality-check analysis.

## Tests

- Known-return-series fixtures for all headline formulas, zero volatility, no trades, negative CAGR, and all-loss drawdown cases.
- Cost-decomposition reconciliation to the backtest ledger.
- IC tests for ties, missing assets, date groups, and perfect/inverse rank.
- Bootstrap seed/reproducibility and expected-direction tests on synthetic series.

## Acceptance criteria

- Every metric table identifies the ledger, return convention, period, benchmark, and cost scenario used.
- Gross/net/cost values reconcile to backtest outputs; NaN/undefined metrics are explained rather than coerced to zero.
- The final comparison includes uncertainty and fold/regime stability, not only a leaderboard.

## Deliverables

Metric library, report schemas, bootstrap/significance utilities, benchmark adapters, summary tables/figures, and formula tests.

