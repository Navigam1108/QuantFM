# Contributing to QuantLab

## Local setup

Use Python 3.12 and install the lightweight development dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest
```

Run the synthetic vertical slice before submitting changes:

```powershell
.\.venv\Scripts\python.exe -m quantlab.cli demo --output $env:TEMP\quantlab-demo
```

## Research changes

- Do not introduce random train/test splits or same-bar execution assumptions.
- Add or update leakage, accounting, or data-contract tests with any feature, target, or backtest change.
- Make data/source/version assumptions explicit in config and manifests.
- Do not commit market data, model weights, virtual environments, credentials, or generated runs.
- Treat the locked test period as read-only: it is not a tuning source.

## Pull requests

Keep changes focused, explain the research impact, include test output, and describe any new data/license requirements. Results based on current-constituent or otherwise survivorship-biased data must be labelled prototype.

