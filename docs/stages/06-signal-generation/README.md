# Stage 06 — Signal generation

## Objective

Convert immutable out-of-sample predictions into tradable, date-wise scores and candidate long/short books. Signal generation is deterministic and model-agnostic; it must not fit on test returns.

## Supported policies

- Regression score: raw prediction, cross-sectionally ranked prediction, or residualised score.
- Classification score: probability, log-odds, expected-return mapping calibrated on training/validation data, or confidence-filtered probability.
- Selection: top/bottom quantile, top-*k*/*bottom-k*, threshold, or long-only top bucket.
- Exposure: long-only, dollar-neutral long-short, beta-neutral, sector-neutral, and cash-aware variants.

## Implementation plan

1. Define `SignalSpec`: score field, transform, universe eligibility, ranking group, quantiles, tie policy, minimum names, neutrality groups, prediction lag, and rebalance schedule.
2. Align each prediction to its executable decision date. Exclude unknown, stale, halted, non-borrowable, price/volume-ineligible, and post-delisting rows before ranking; record the reason for every exclusion.
3. Rank eligible names only within the configured cross-section. Winsorise or robust-standardise prediction scores using contemporaneous eligible data, with deterministic tie breaking by stable asset ID.
4. Translate rank into target sign and preliminary strength. Neutralise by group only with data available at the decision date; expose drift caused by sparse groups rather than silently relaxing the rule.
5. Emit a signal ledger containing raw prediction, transformed score, rank, selection flag, side, and all eligibility/neutrality diagnostics.

## Critical controls

Avoid tuning quantile cutoffs, confidence filters, sector constraints, or rebalance frequency on the locked test period. A regression score is not automatically an expected return and a class probability is not automatically a sizing signal; mappings must be separately named and validation-selected. Long-only and long-short results are separate strategies, not interchangeable views of the same result.

## Tests

- Date-wise ranking/tie, missing score, small-universe, and top/bottom overlap tests.
- Tests that the signal uses OOS predictions only and that no future realised return is accessible.
- Dollar/sector/beta-neutrality tests with infeasible-group behaviour explicitly asserted.
- Rebalance calendar, stale-prediction, borrowability, and deterministic-order tests.

## Acceptance criteria

- The same prediction ledger and `SignalSpec` yield identical signal rows.
- Every selected or excluded asset has an auditable decision reason.
- Net exposure, gross exposure, selected-count, and group exposures are reported per date before portfolio optimisation.

## Deliverables

Signal specification, score transforms, rank/selection engine, neutrality module, signal ledger, diagnostics, and tests.

