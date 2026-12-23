# Energy Intelligence — User Guide

## Start the Application

From the prepared project directory:

    sudo docker compose up -d --wait --wait-timeout 180

Open http://localhost:8501 in a browser.

## Executive Overview

Review portfolio-level indicators and historical
inspection priorities.

## Energy Forecasting

Select a building and historical date range.
Compare observed electricity consumption against
model predictions.

## Anomaly Detection

Review unusual consumption deviations, severity
levels and persistent anomaly events.

## Inspection Priority

Review ranked buildings, risk scores, risk drivers
and recommended inspection actions.

## Building Details

Investigate the selected building's historical
energy behavior and assessment context.

## Data Quality

Review missing, imputed and excluded observations.

Buildings with insufficient data should be investigated
for data quality before relying on their risk assessment.

## API

Open http://localhost:8000/docs.

Swagger UI provides interactive API documentation
and historical inference request testing.

## MLflow

Open http://localhost:5000 to inspect registered
model versions and experiment information.

## Troubleshooting

Check service status:

    sudo docker compose ps

Inspect logs:

    sudo docker compose logs --tail=100 api
    sudo docker compose logs --tail=100 dashboard
    sudo docker compose logs --tail=100 mlflow

Restart services if necessary:

    sudo docker compose restart

Stop services:

    sudo docker compose down

The application requires prepared local datasets,
trained model artifacts and MLflow storage.

## Interpretation

All assessments are historical.

Anomaly candidates and risk scores support inspection
decisions but do not replace engineering verification.
