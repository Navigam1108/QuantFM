# Stage 15 — CI/CD

## Objective

Deliver a reproducible, tested research platform with clear separation between fast code-quality checks and expensive/licensed data/model evaluations.

## Pipeline design

| Job | Trigger | Responsibilities |
| --- | --- | --- |
| Quality | pull request / push | Ruff format/lint, type checks, docs-link checks, secret scan. |
| Unit | pull request / push | Deterministic synthetic-data unit tests and coverage threshold. |
| Integration | pull request / scheduled | DuckDB/Parquet, tracking, API, and vertical-slice ledger tests. |
| Optional model | manual / scheduled | Pinned TabFM smoke test with explicit cache/token/license setup; not required for PR merge. |
| Build | protected branch/tag | Build Docker image, generate SBOM, vulnerability scan, publish only after policy checks. |
| Research regression | scheduled/manual | Re-run a frozen tiny benchmark and compare ledgers/metrics with tolerance; never silently update a headline result. |

## Implementation plan

1. Add `pyproject.toml` with locked dependency strategy, Ruff, Pytest, coverage, type checker, and test markers (`unit`, `integration`, `network`, `tabfm`, `slow`).
2. Create GitHub Actions with pinned action versions, least-privilege permissions, dependency cache keyed by lockfile, concurrency cancellation for superseded PRs, and artifact retention rules.
3. Build multi-stage Docker images: a slim runtime image, optional GPU/TabFM image, non-root execution, pinned base digest, health check, and no embedded datasets/secrets.
4. Add pre-commit checks, license/dependency review, secret scanning, container/SBOM scanning, and deterministic build metadata.
5. Make CI fixtures synthetic or explicitly redistributable. Never download vendor data, invoke billable APIs, or redistribute TabFM weights from a default workflow.

## Tests and acceptance criteria

- A clean clone installs, formats, lints, tests, and builds with documented commands.
- Required checks prevent merge on failures; optional network/TabFM checks report separately rather than flaking core CI.
- Docker image executes health and a small API/CLI smoke test as non-root.
- Dependency/license, security scan, and documentation link failures are visible in CI; artifacts include run logs and test reports.

## Deliverables

`pyproject.toml`, lockfiles, pre-commit configuration, GitHub Actions workflows, Dockerfiles/Compose, SBOM/security configuration, contributor setup instructions, and CI badges in the root README.

