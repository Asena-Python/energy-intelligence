# Energy Intelligence — Live Demo Scenario

## Before the Presentation

Start Docker services:

    sudo docker compose up -d --wait --wait-timeout 180

Verify that all three services are healthy:

    sudo docker compose ps

Open these browser tabs:

- http://localhost:8501
- http://localhost:8000/docs
- http://localhost:5000

## 1. Business Problem

Explain the facility manager's need to prioritize
building inspections using energy consumption data.

## 2. Executive Overview

Introduce the dataset and portfolio-level indicators.

## 3. Energy Forecasting

Select an available historical building and period.

Explain actual versus predicted electricity consumption
and the 54.22% MAE improvement over the seasonal baseline.

## 4. Anomaly Detection

Demonstrate residual-based anomaly detection.

Explain why deviations require engineering investigation.

## 5. Inspection Priority

Locate Lamb_assembly_Tasha in the historical ranking.

Explain its risk score, main risk drivers and recommended
inspection actions.

Clarify that risk scores are relative priorities.

## 6. Data Quality

Demonstrate the importance of missing and excluded data.

Explain why insufficient observations should not be
interpreted as normal energy behavior.

## 7. MLOps

Briefly show FastAPI documentation and MLflow.

Mention Docker deployment, automated CI, 1,554 successful
independent tests and 99.70% Pipeline and API coverage.

## 8. Closing

Energy Intelligence connects historical energy analytics
with actionable facility management decisions.

## Backup Plan

Keep the local Docker environment running.

Use exported monitoring HTML figures and technical
reports if the interactive demo encounters a problem.

No internet connection is required for the prepared
local application and offline monitoring figures.
