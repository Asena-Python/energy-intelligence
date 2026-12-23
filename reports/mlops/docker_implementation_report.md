# Docker Containerization and Integration Report

## 1. Objective

Package the Energy Intelligence application into a reproducible
local container environment using Docker and Docker Compose.

## 2. Environment

- Docker Engine: 29.10.2
- Docker Compose: 5.8.1
- Platform: Windows with WSL2 and Docker Desktop
- Python base image: 3.12.9-slim-bookworm
- Runtime image: energy-intelligence:1.0.0
- Pinned runtime dependencies: 104
- Initial image build duration: 125.4 seconds
- Reported image disk usage: 1.74 GB
- Reported compressed content size: 361 MB

## 3. Container Architecture

| Service | Host Port | Responsibility |
|---|---:|---|
| MLflow | 5000 | Experiment tracking and model registry |
| FastAPI | 8000 | Historical inference API |
| Streamlit | 8501 | Energy management dashboard |

All services share one runtime image.
Host ports are restricted to localhost.
The API communicates with MLflow through the internal Docker network.
The dashboard retains its existing application architecture;
dashboard-to-API communication is not asserted.

## 4. Dependency Management

Runtime dependencies are consolidated from the validated application,
MLOps and API environments.

The image includes libgomp1 for LightGBM execution.
Containers execute under a non-root application user.
Dependency installation and pip consistency checks completed
successfully during the image build.

## 5. Storage Management

- Historical data: approximately 2.6 GB
- Model files: approximately 34 MB
- MLflow storage: approximately 171 MB

Large datasets, model files and MLflow storage are excluded from
the Docker build context.

Historical data and model directories are mounted read-only
for the API and dashboard services.

MLflow storage uses a persistent writable bind mount.

## 6. Model Registry Integration

The existing MLflow database passed its SQLite integrity check.
A local backup was created before container startup.

The registered forecasting model retains its existing versions.
The champion alias resolves to registry version 2.
Model weights were not retrained.

## 7. Runtime Validation

- Container health checks: 3/3 successful
- Runtime integration checks: 31/31 successful
- Real historical inference: 168 hourly records
- Forecast records preserved: 168/168
- Anomaly records preserved: 168/168
- Records dropped: 0
- Pipeline execution stages: 8/8
- Internal pipeline validation: 46/46
- Invalid date rejection: successful
- Service recovery after invalid request: successful
- Dashboard visual inspection: 6/6 pages, manually confirmed

## 8. Performance Evaluation

The benchmark uses one historical building, five request windows,
five warmup requests and 25 measured sequential HTTP requests.

| Hours | Local Mean (s) | Docker Mean (s) | Docker P95 (s) | Mean Difference |
|---:|---:|---:|---:|---:|
| 24 | 0.240249 | 0.266460 | 0.290846 | +10.91% |
| 168 | 0.244703 | 0.248108 | 0.256891 | +1.39% |
| 720 | 0.325811 | 0.316472 | 0.331562 | -2.87% |
| 1440 | 0.357479 | 0.358374 | 0.362554 | +0.25% |
| 2208 | 0.429574 | 0.431527 | 0.439308 | +0.45% |

Response timing includes the local HTTP round trip and response
transfer. JSON parsing and response validation occur after timing.

The observed Docker and local API response times are broadly
comparable in this limited benchmark.

## 9. Resource Observations

One Docker statistics snapshot reported:

- FastAPI: 719.8 MiB
- Streamlit: 62.78 MiB
- MLflow: 1.797 GiB

These are point-in-time observations, not peak memory measurements
or production resource requirements.

## 10. Reproduction Instructions

Prerequisites:

- Docker Engine and Docker Compose
- Existing historical data and model directories
- Existing compatible MLflow database and artifact storage
- Available local ports 5000, 8000 and 8501

Stop conflicting host services and back up MLflow storage before
starting the container environment.

```bash
sudo docker compose config --quiet
sudo docker compose build mlflow
sudo docker compose up -d --wait --wait-timeout 180
sudo docker compose ps
```

Application endpoints:

- MLflow: http://localhost:5000
- FastAPI: http://localhost:8000/docs
- Dashboard: http://localhost:8501

From the existing host Python environment:

```bash
python docker/validate_runtime.py
```

Stop containers without deleting bind-mounted data:

```bash
sudo docker compose down
```

## 11. Limitations

- Docker daemon access currently requires sudo in the local WSL session.
- A fresh GitHub clone does not contain the excluded historical data,
  model binaries or local MLflow database and artifacts.
- Base image tags and pinned dependencies are not digest-locked
  or hash-locked.
- Performance measurements are local, sequential and single-building.
- Five repetitions per scenario provide limited percentile evidence.
- Concurrent load, cloud deployment and production security hardening
  have not been validated.
- Container health does not guarantee continuous dependency availability.
- No live meter ingestion, model retraining, confirmed equipment fault
  detection or verified energy savings are claimed.

## 12. Final Status

Final configuration and artifact checks: 32/32.

Docker containerization and local integration completed successfully.
Production deployment is outside the scope of this stage.

Next stage: CI/CD with GitHub Actions.
