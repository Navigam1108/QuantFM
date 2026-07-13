# Stage 08 — Realistic backtester

## Objective

Simulate orders, fills, holdings, costs, financing, corporate actions, and P&L from target weights without using future prices. The backtester must be a transparent ledger, not a single-return formula.

## Event and timing model

At each decision timestamp: receive target weights → compare with prior holdings → create orders → apply order eligibility/participation limits → fill at the configured next executable bar price plus adverse slippage → charge costs → mark holdings and cash → accrue borrow/financing → process corporate actions/delisting events. The initial version is daily-bar aware and must make its fill assumptions prominent; it cannot claim intraday execution accuracy from daily OHLCV.

## Cost model

Separate one-way costs into commissions/fees, half-spread, and market impact. Start with a fixed-bps configuration for comparability, then add a liquidity-aware impact function based on lagged ADV and participation. Apply annual borrow rates daily to short market value; allow missing or hard-to-borrow names to be excluded, penalised, or blocked according to predeclared policy. Implement low/base/stress scenarios from the [research protocol](../../RESEARCH_PROTOCOL.md).

## Implementation plan

1. Define immutable event schemas for targets, orders, fills, positions, cash, corporate actions, daily marks, and P&L attribution.
2. Implement fill engines for next-open, close-to-close proxy, and configurable delay. For daily bars, use conservative slippage and never assume a favourable intraday price.
3. Implement a portfolio ledger with cash, realised/unrealised P&L, fees, borrow, dividends, splits, delisting settlements, and residual unfilled quantities.
4. Rebalance at daily, weekly, or monthly schedules but retain daily marks. Enforce position limits, leverage, borrowability, liquidity caps, and no-trade calendars before fills.
5. Reconcile every day: `start_equity + trading_pnl + cash_flows - costs = end_equity`. Persist all ledgers, not only an equity curve.

## Tests

- Hand-calculated two-asset fixtures for buys, sells, shorts, covering, fees, borrow, dividends, splits, and delistings.
- Gap/open-price, partial-fill, zero-volume, suspension, stale-price, and unfillable-order tests.
- Accounting identities, no-look-ahead fill timing, cost sign, cash/position reconciliation, and deterministic-run tests.
- Sensitivity test ensuring higher cost assumptions cannot improve returns with identical fills.

## Acceptance criteria

- A run produces orders, fills, daily holdings, P&L, exposures, and component costs that reconcile exactly (within currency rounding).
- All primary cost scenarios run from one frozen prediction/signal/portfolio ledger.
- Reports clearly label execution-price assumptions and limitations of the available data.

## Deliverables

Event schemas, execution/fill engine, accounting ledger, corporate-action processor, cost/borrow modules, reconciliation report, and fixtures/tests.

