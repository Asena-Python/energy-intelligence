# Energy Intelligence

### Building Energy Forecasting, Anomaly Detection and Inspection Prioritization

Energy Intelligence is an end-to-end machine learning
and decision-support system designed to help facility
managers identify buildings requiring priority inspection.

## Business Problem

Which buildings should be inspected first, and why?

The system combines electricity consumption forecasting,
anomaly detection, composite risk scoring and actionable
inspection recommendations.

## Dataset

Building Data Genome Project 2 (BDG2).

- 19 sites
- 1,578 buildings
- 27,684,432 hourly records
- Historical coverage: 2016–2017
- Electricity consumption and building metadata

Sources:

- https://github.com/buds-lab/building-data-genome-project-2
- https://doi.org/10.1038/s41597-020-00712-x

## System Architecture

    Historical Building Data
              |
        Preprocessing
              |
      Exploratory Analysis
              |
      Feature Engineering
              |
      LightGBM Forecasting
              |
       Anomaly Detection
              |
         Risk Scoring
              |
    Inspection Recommendations
              |
      Dashboard and FastAPI

MLflow supports model versioning and registry management.
Docker Compose provides local application deployment.
GitHub Actions provides automated testing and build validation.

## Key Results

| Metric | Result |
|---|---:|
| Engineered features | 49 |
| Final model inputs | 47 |
| Forecast horizon | 1 hour |
| Forecast MAE | 6.2145 kWh |
| Forecast RMSE | 61.6481 kWh |
| MAE improvement over 24-hour baseline | 54.22% |
| Median building-level MASE | 0.3894 |
| Anomaly evaluation records | 3,345,262 |
| Anomaly candidates | 80,004 |
| Persistent events (24+ hours) | 21 |
| Buildings with risk scores | 1,277 |
| Critical-priority buildings | 64 |
| Independent automated tests | 1,554 passed |
| Pipeline and API coverage | 99.70% |

Forecast metrics use the common test evaluation subset.
Anomaly and monitoring metrics use their respective
eligible historical observations.

## Technology Stack

- Python 3.12.9
- Pandas, NumPy, SciPy, PyArrow
- LightGBM, Optuna, Scikit-learn
- Streamlit, Plotly
- FastAPI, Uvicorn
- MLflow
- Docker Compose
- GitHub Actions
- Pytest

## Repository Structure

    energy-intelligence/
    |-- notebooks/
    |-- src/
    |-- app/
    |-- pipeline/
    |-- api/
    |-- mlops/
    |-- monitoring/
    |-- tests/
    |-- reports/
    |-- docs/
    |-- models/
    |-- data/
    |-- Dockerfile
    |-- .github/workflows/

Large datasets, trained model binaries and local MLflow
storage are excluded from version control.

## Local Deployment

An existing prepared environment must contain the required
processed datasets, model artifacts and MLflow storage.

Start the application:

    sudo docker compose up -d --wait --wait-timeout 180

Application endpoints:

| Service | Address |
|---|---|
| Dashboard | http://localhost:8501 |
| API | http://localhost:8000 |
| Swagger UI | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |

Stop the application:

    sudo docker compose down

A fresh clone alone is not sufficient to start the complete
data-dependent application.

## Dashboard Features

- Executive Overview
- Energy Forecasting
- Anomaly Detection
- Inspection Priority
- Building Details
- Data Quality

## Documentation

- [Technical Report](docs/technical_report.md)
- [User Guide](docs/user_guide.md)
- [Live Demo Scenario](docs/demo_scenario.md)
- [Model Monitoring](reports/monitoring/monitoring_implementation_report.md)
- [CI/CD Report](reports/mlops/cicd_implementation_report.md)
- [Deployment Report](reports/mlops/deployment_report.md)

## Limitations

The application operates on historical data.

Risk scores represent relative inspection priorities,
not equipment failure probabilities.

Detected anomalies require engineering investigation.
They do not establish confirmed equipment faults or
quantified energy savings.

The project is a locally deployed capstone prototype,
not a production-certified energy management system.

No paid cloud infrastructure is required.

## Author

E. Asena Özdemir

Electrical and Electronics Engineer |
Data Science and Machine Learning

Workintech Data Science Capstone Project
