# Stage 07 — Portfolio construction

## Objective

Transform approved signals into feasible target weights while separating predictive merit from risk, capacity, and mandate decisions.

## Construction methods

| Method | Use | Initial safeguards |
| --- | --- | --- |
| Equal weight | Primary transparent benchmark | Per-name cap, gross/net targets, cash residual. |
| Inverse-volatility / risk parity | Reduce concentration in volatile names | Volatility floor, estimation window, turnover control. |
| Volatility scaling | Stabilise portfolio risk | Lagged realised volatility, leverage cap, cash fallback. |
| Kelly fraction (bonus) | Research sensitivity only | Fractional Kelly, strict cap, no headline default. |

All methods support maximum position, maximum gross/net leverage, turnover penalty, sector/industry limits, liquidity/ADV limits, minimum cash, and optional beta-neutral constraints.

## Implementation plan

1. Define `PortfolioSpec` with chosen construction, sizing score, risk-estimation window, position/leverage bounds, group constraints, borrow/short policy, ADV participation cap, and rebalance schedule.
2. Estimate volatility, covariance, beta, and group exposure from information available before the decision. Use robust fallbacks for sparse histories and record inputs.
3. Construct target weights from signal scores, then project/optimise into the feasible region using a deterministic solver and explicit tolerance policy. Prefer equal-weight as the initial headline construction.
4. Convert target weights to target notional using prior marked equity. Do not use the next fill price or same-day return to size the previous decision.
5. Emit a target-weight ledger with unconstrained weights, final weights, binding constraints, optimiser status, expected turnover, and exposure diagnostics.

## Risk and capacity policy

Portfolio optimisation can manufacture apparent improvements by changing exposure rather than exploiting model information. Report a simple equal-weight implementation beside each optimised result. All constraints must be identical across models in primary comparisons. Liquidity must use lagged dollar volume; cap trade size as a configured fraction of ADV and leave residual cash/position when capacity is insufficient.

## Tests

- Bounds, gross/net, position count, sector, beta, and cash-conservation invariants.
- Infeasible constraint fixture with a controlled fallback or explicit failure—never silently violated constraints.
- Tests for lagged risk/ADV data and no same-day information leak.
- Optimiser determinism and target-weight reconciliation across long-only and long-short cases.

## Acceptance criteria

- Every target-weight row obeys configured constraints or is explicitly marked infeasible.
- Constraint diagnostics reconcile with weights and feed directly to the execution layer.
- Equal-weight and at least one risk-controlled method are available behind the same contract.

## Deliverables

Portfolio specification, estimators, equal-weight and constrained optimisers, exposure reports, target-weight ledger, and invariant tests.

