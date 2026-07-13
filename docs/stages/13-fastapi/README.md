# Stage 13 — FastAPI

## Objective

Expose validated research workflows through a secure, asynchronous FastAPI service. The API schedules and retrieves reproducible runs; it is not an unaudited endpoint for live trading decisions.

## Initial endpoints

| Endpoint | Behaviour |
| --- | --- |
| `POST /train` | Validate a model/dataset config and start a training or TabFM-context preparation job. |
| `POST /predict` | Score a persisted model or approved TabFM run against a versioned input schema. |
| `POST /backtest` | Submit a fully specified backtest from OOS predictions/config; return job ID. |
| `GET /metrics/{run_id}` | Return stored metrics and comparability metadata. |
| `GET /experiments` | Filter experiment metadata with pagination. |
| `GET /report/{run_id}` | Return the immutable report/artifact links. |

## Implementation plan

1. Model all payloads with strict Pydantic schemas, enumerated task/config references, bounds, and explicit version fields. Do not accept arbitrary Python expressions, filesystem paths, or unrestricted provider URLs.
2. Run long jobs through a queue/worker abstraction; endpoints return a job/run ID, status, cancellation policy, and structured error. Workers receive a frozen config and create an MLflow run.
3. Add authentication/authorisation, rate limits, request IDs, audit logs, CORS policy, health/readiness endpoints, and safe exception handling before shared deployment.
4. Serve prediction only from persisted artifact IDs and schema checks. Raw model upload, live broker integration, and automatic order submission are out of scope.
5. Version the API and produce OpenAPI examples based on the vertical slice. Include a research-only/TabFM-license notice in docs and responses where relevant.

## Tests and acceptance criteria

- Contract tests cover valid/invalid requests, schema mismatch, asynchronous status progression, timeout/cancellation, and run ownership.
- Security tests reject traversal, arbitrary URLs/code, untrusted artifact references, and unauthorised access.
- Integration tests prove `/backtest` produces the same artifact/metrics as the CLI with the same resolved config.
- Endpoint responses expose run provenance and never report provisional metrics as a completed research conclusion.

## Deliverables

FastAPI app, schemas, job abstraction, auth/audit middleware, OpenAPI documentation, integration/security tests, and Docker deployment configuration.

