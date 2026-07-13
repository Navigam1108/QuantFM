# QuantLab documentation

This documentation is the project contract. Change it through review whenever a decision can alter reported performance, reproducibility, or the interpretation of the research question.

| Document | Purpose |
| --- | --- |
| [Research protocol](RESEARCH_PROTOCOL.md) | The falsifiable study design and anti-leakage requirements. |
| [Implementation plan](IMPLEMENTATION_PLAN.md) | Delivery order, interfaces, milestones, and test gates. |
| [Stage plans](stages/README.md) | Detailed README for each of the fifteen stages. |
| [GPU training profiles](GPU_TRAINING.md) | RTX 4050, H100, and Slurm launch guidance. |
| [H100 runbook](H100_RUNBOOK.md) | Remote bootstrap, artifact retrieval, and time-boxed H100 work plan. |
| [Implementation status](IMPLEMENTATION_STATUS.md) | Current working vertical slice, known limitations, and next gates. |

## Documentation rules

- A configuration change that can affect a headline metric needs an experiment ID and a changelog entry.
- A data source, universe, or corporate-action assumption must be visible in every generated report.
- A reported metric must link to its prediction ledger, trades, configuration, software revision, and data snapshot.
- Results from exploratory tuning never become final evidence until re-run unchanged on the locked holdout.
