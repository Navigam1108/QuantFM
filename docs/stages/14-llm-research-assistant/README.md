# Stage 14 — LLM research assistant

## Objective

Generate concise, evidence-grounded post-experiment summaries that help a researcher interpret results and choose the next valid experiment. The assistant is a reporting aid, not a source of metrics, trades, or investment recommendations.

## Input contract

The assistant receives a read-only, structured `ExperimentEvidence` artifact: resolved config; data/universe warnings; model/runtime metadata; comparable-baseline table; per-fold gross/net metrics; cost sensitivity; IC/calibration/diagnostic summaries; confidence intervals; reconciliation state; and links to plot/table artifacts. It never receives credentials, raw private data, or unbounded filesystem/network tools.

## Output contract

Produce JSON and Markdown with fixed sections: `research_question`, `setup`, `observations`, `comparison`, `robustness`, `failure_analysis`, `limitations`, `next_experiments`, `evidence_links`, and `disclaimer`. Every material claim must cite an evidence field or say “not established.” The report must distinguish a prediction metric from a portfolio metric and gross from net performance.

## Implementation plan

1. Build a deterministic evidence extractor that rounds/formats values but never recalculates them. Validate completeness and attach material warnings before prompting.
2. Use a structured-output schema and a system prompt that forbids inventing causality, unsupported significance, live-trading advice, or claims beyond the locked/OOS scope.
3. Add rule-based prechecks: explicit no-result state, non-comparable baseline warning, prototype/survivorship warning, cost-reconciliation failure, and missing uncertainty warning.
4. Validate generated JSON, map each cited claim to evidence, and reject/repair unsupported citations. Store prompt template/version, model ID, response, evidence hash, and validation result in MLflow.
5. Offer next experiments only from a preapproved catalogue (for example cost sensitivity, feature ablation, window comparison, sector-neutral portfolio) and label them exploratory unless preregistered.

## Tests

- Fixture tests for TabFM win, TabFM loss, non-comparable runs, missing metrics, and failed reconciliation.
- Schema, citation-grounding, disclaimer, prompt-injection, and sensitive-data redaction tests.
- Evaluation set reviewed against the rule that a negative result remains valuable and is not spun as a success.

## Acceptance criteria

- Every summary is traceable to a run/evidence hash and contains all material warnings.
- Unsupported numerical claims fail validation instead of reaching the dashboard/API.
- The assistant never changes experiment state, submits trades, or replaces a statistical conclusion.

## Deliverables

Evidence schema/extractor, prompt templates, structured report generator, grounding validator, evaluation fixtures, and report examples.

