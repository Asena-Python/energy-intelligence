# FastAPI Development and Validation Report

## 1. Executive Summary

The Energy Intelligence inference pipeline has been
exposed through a versioned REST API for historical
building-level energy analysis.

The service integrates the registered forecasting model,
anomaly detection, historical risk assessment and
inspection recommendations.

## 2. API Architecture

Client -> FastAPI -> Inference Pipeline -> Model and Data

- API version: 1.0.0
- Execution mode: Historical Inference
- Model alias: champion
- Forecast horizon: 1 hour
- Historical window: 2017-10-01 to 2017-12-31
- Host: 127.0.0.1
- Port: 8000

## 3. Runtime Dependencies

- fastapi: 0.168.4
- uvicorn: 0.58.0
- pydantic: 2.14.4
- httpx: 0.29.0

## 4. API Endpoints

| Method | Endpoint |
|---|---|
| GET | `/` |
| GET | `/health` |
| GET | `/ready` |
| GET | `/api/v1/model/info` |
| GET | `/api/v1/pipeline/info` |
| POST | `/api/v1/inference` |

## 5. Request and Response Contracts

Requests contain site_id, building_id, start_date
and end_date. Date ranges are inclusive.

Responses contain nine structured fields covering
request metadata, model metadata, data quality,
forecasts, anomalies, events, historical risk,
inspection recommendations and execution metadata.

## 6. Pipeline Lifecycle

- Pipeline initialized once during application startup.
- Shared inference access protected by a lock.
- Startup failures prevent successful service startup.
- Readiness indicates pipeline initialization.
- Readiness is not continuous dependency monitoring.

## 7. Error Handling

- HTTP 422: request validation failure.
- HTTP 503: unavailable initialized pipeline.
- HTTP 500: unexpected internal error.
- Request identifiers support diagnostic correlation.
- Internal exception details are not returned for HTTP 500.

## 8. Interactive Documentation

- Swagger UI: /docs
- ReDoc: /redoc
- OpenAPI specification: /openapi.json

## 9. Automated Testing

Results recorded from the completed pytest executions:

| Metric | Result |
|---|---:|
| Total tests passed | 1517 |
| Failed tests | 0 |
| New API tests | 72 |
| Independent API tests | 66 |
| External API tests passed | 6 |
| Default suite passed | 1506 |
| Default suite skipped | 11 |
| Full suite duration | 55.02 seconds |
| Full suite warnings | 2 |

## 10. Code Coverage

- Statements: 1360/1363
- Branches: 611/614
- Combined coverage: 99.70%
- Coverage scope: pipeline and api packages.
- Pipeline validation scripts excluded by configuration.
- Coverage does not represent the entire repository.

## 11. Live HTTP Performance

| Hours | Requests | Mean (s) | P95 (s) | Max (s) | Size (KiB) |
|---:|---:|---:|---:|---:|---:|
| 24 | 5 | 0.2402 | 0.2561 | 0.2588 | 41.85 |
| 168 | 5 | 0.2447 | 0.2490 | 0.2496 | 187.21 |
| 720 | 5 | 0.3258 | 0.3796 | 0.3882 | 751.15 |
| 1440 | 5 | 0.3575 | 0.3683 | 0.3692 | 1616.20 |
| 2208 | 5 | 0.4296 | 0.4399 | 0.4410 | 2704.12 |

Benchmark methodology:

- Five scenarios and five measured requests per scenario.
- Five warm-up requests excluded.
- Single building: Lamb_assembly_Tasha.
- Sequential local HTTP requests.
- HTTP round-trip timing includes response transfer.
- Client-side JSON validation excluded from timing.
- Application initialization excluded.
- P95 estimates based on five observations per scenario.
- No concurrent-load or production SLA claims.

## 12. Known Warnings

- Starlette TestClient HTTPX deprecation warning.
- MLflow PythonModel predict type-hint warning.
- Both warnings were non-fatal during validation.

## 13. Limitations and Operational Scope

- Historical data only; no live meter integration.
- Historical risk scores are not recalculated.
- Risk context is not specific to the selected date range.
- Anomaly candidates are not confirmed equipment faults.
- No verified energy savings are claimed.
- Authentication and production security are not implemented.
- Request schema uses Pydantic date coercion.
- Unknown building and downstream resource errors
  require further domain-specific error classification.
- Synthetic API tests mock the pipeline and serializer.
- Real integration tests cover one selected building.
- Local data and MLflow artifacts are required.
- A fresh Git clone alone cannot reconstruct these resources.
- No production deployment or concurrent load validation.

## 14. Local Execution

Start the configured MLflow server before running:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs

## 15. Final Validation

Report and artifact checks: 22/22 PASSED.

FastAPI development and local validation completed.

Next phase: Docker Containerization.
