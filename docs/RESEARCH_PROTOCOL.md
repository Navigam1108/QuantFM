# Research protocol

## 1. Hypothesis and unit of analysis

**Null hypothesis:** after applying a fixed, realistic execution model, TabFM does not improve the locked-period net risk-adjusted return or cross-sectional predictive skill relative to matched conventional ML baselines.

Each observation is `(decision_timestamp, asset_id)`. Features must be knowable by the decision timestamp. For end-of-day features, the reference implementation makes a target weight after the close on day *t* and executes at a configurable, documented price on *t + 1*. Labels must match that execution convention; for example, an open-to-open next-day label is appropriate when orders are assumed filled at the next open. Never use the same close both to calculate a feature and to assume a fill without explicitly modelling an after-close execution assumption.

## 2. Data eligibility

The headline study requires a point-in-time historical universe, historical identifiers, delisting returns, corporate-action-adjusted prices, and an availability timestamp for every external datum. It must include inactive securities that met the universe rules at the time. A current-constituent download, vendor-adjusted history with no delistings, or unversioned API pull is allowed only for smoke tests and must be watermarked **prototype / survivorship-biased**.

Store raw provider responses immutably with retrieval time, request parameters, checksum, provider revision, and license. Build cleaned bars as a separate reproducible layer. No network fetch occurs during a backtest.

## 3. Split policy

Use chronological walk-forward folds. Example initial fold: train 2010–2017, validate 2018, test 2019; then advance one year. The final period (for example 2024–2025) is locked before model selection and is run once. The validation window selects hyperparameters, feature variants, context policy, and portfolio parameters; the test window is evaluation only.

For overlapping *h*-day labels, purge observations whose label windows intersect the validation/test boundary and embargo at least *h* trading sessions after a boundary. Scalers, imputers, encoders, cross-sectional normalisers, feature selectors, calibrators, and TabFM context construction are fitted from training data only for each fold.

## 4. Fair comparison

All models receive the same row set, feature schema, training history, target, decision schedule, signal transform, portfolio constraints, and execution/cost model. Hyperparameter search is allowed only inside each fold's training/validation period. Record the search budget and compute cost. TabFM is evaluated in both its documented zero-shot mode and any explicitly labelled optional ensemble/context variants; do not call `fit()` training in reports because it does not update TabFM weights.

Primary baselines: naive equal-weight universe, equal-weight top/bottom signal, logistic regression (classification) or ridge (regression), random forest, LightGBM, CatBoost, and XGBoost. Any baseline omitted because of data/compute limits must be stated.

## 5. Execution and costs

Maintain three predeclared cost scenarios, applied identically to each model:

| Scenario | One-way all-in equity trading cost | Short borrow | Purpose |
| --- | ---: | ---: | --- |
| Low | 5 bps | 50 bps/year | Highly liquid large-cap sensitivity |
| Base | 15 bps | 150 bps/year | Headline result |
| Stress | 35 bps | 500 bps/year | Capacity and adverse-liquidity sensitivity |

The implementation must separately account for commissions/fees, half-spread, market impact/slippage, and daily borrow accrual. Costs are charged on traded notional; borrow is charged on short market value. The model must expose a liquidity-aware option based on dollar volume and cap orders/positions accordingly. Corporate actions, unfillable orders, holiday calendars, cash, financing, and delisted positions must be reconciled in the ledger.

## 6. Primary endpoints and decision rule

Primary endpoints on concatenated locked out-of-sample days are: annualised net Sharpe, maximum drawdown, annualised return, turnover, rank IC/ICIR, and net active return versus the naive benchmark. Report gross and each cost scenario, but make the decision from the Base case.

Predeclare a candidate as **supported** only if it simultaneously has: (a) higher Base-case net Sharpe than every primary tuned GBDT baseline by at least 0.15; (b) positive rank IC with a two-sided block-bootstrap 95% confidence interval excluding zero; (c) positive net Sharpe in at least 75% of walk-forward test folds and in each predeclared cost scenario; and (d) no dependence on a single year, sector, or top-decile liquidity bucket. These are research thresholds, not economic guarantees.

Use block bootstrap on daily strategy returns and report confidence intervals for the Sharpe difference. If more than one feature set, horizon, signal rule, or model variant was searched, report the total research family and a multiple-testing-aware statistic (for example a deflated Sharpe ratio or a reality-check-style procedure). Do not claim significance from a single best configuration.

## 7. Required artifacts per run

- Immutable dataset manifest and universe membership snapshot.
- Feature manifest, availability rules, label definition, and split boundaries.
- Fully resolved configuration, random seeds, package lockfile, hardware, and source revision.
- Per-fold prediction ledger and calibration outputs.
- Target weights, orders, fills, daily holdings, costs, P&L, and exposure ledger.
- Metrics, plots, confidence intervals, model/runtime comparison, and generated research report.

## 8. Stop conditions

Stop and label a run invalid when data coverage changes inside a fold without a recorded revision, any feature is future-looking, a split leaks overlapping labels, costs cannot reconcile to trade notional, or a locked period is reused to tune a decision. A negative result is a valid and valuable answer to the research question.

