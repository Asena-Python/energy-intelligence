# Deployment Report

## Deployment Strategy

Local Docker Compose deployment was selected to avoid
additional cloud hosting costs and support a live demo.

## Application Services

- Streamlit: http://localhost:8501
- FastAPI: http://localhost:8000
- Swagger UI: http://localhost:8000/docs
- MLflow: http://localhost:5000

## Startup

    sudo docker compose up -d --wait --wait-timeout 180

## Shutdown

    sudo docker compose down

## Service Status

    sudo docker compose ps

## Validation

Seven HTTP endpoint smoke checks passed.
All three application services are accessible locally.

## Requirements and Limitations

Docker and local historical data, model artifacts
and MLflow storage are required.

Services are bound to localhost.
No paid cloud infrastructure is required.
No public hosting or production readiness is claimed.
The application uses historical data rather than live
building telemetry.
