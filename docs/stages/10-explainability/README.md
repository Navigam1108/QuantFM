# Stage 10 — Explainability

## Objective

Provide diagnostics that help researchers understand model behaviour without turning retrospective explanations into causal claims or leaking OOS data into training.

## Outputs

- Tree-model feature importance: gain/split measures plus permutation importance on OOS folds.
- SHAP summaries and dependence plots for supported tree models, sampled deterministically by fold/date.
- TabFM diagnostics: prediction distribution, confidence/entropy (classification), local perturbation or permutation sensitivity where technically valid, context policy, and latency.
- Calibration curves, Brier score/log loss for probabilities, residual/error slices, and prediction drift by time, sector, and liquidity.

## Implementation plan

1. Define a common diagnostic artifact keyed by experiment/model/fold/feature version and source prediction ledger.
2. Generate importance inside a fold using training features for intrinsic model measures and OOS rows for permutation/error diagnostics. Do not aggregate incompatible feature encodings without mapping them to the feature registry.
3. Compute calibration only for probabilistic models and fit any calibrator within training/validation, never on test outcomes.
4. Add stability views: importance rank across folds, prediction distribution shift, error by regime, and performance by feature-missingness bucket.
5. Treat explanation modules as optional for TabFM unless they are validated against its released API. State exactly which diagnostic is available rather than presenting tree SHAP as a TabFM explanation.

## Tests and acceptance criteria

- Diagnostic outputs preserve source row IDs/fold IDs and cannot read locked outcomes for fitting.
- SHAP/permutation sampling is seeded; unsupported model/diagnostic combinations fail with an actionable message.
- Calibration, slice, and drift formulas have deterministic fixtures.
- Reports distinguish correlation/attribution from economic causation and identify OOS-only analyses.

## Deliverables

Diagnostic interfaces, tree/linear/TabFM-specific adapters, calibration and error-analysis reports, stability plots, and tests.

