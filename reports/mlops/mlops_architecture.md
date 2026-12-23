# Energy Intelligence
## MLOps Architecture & Environment

### 1. Objective

Transform the existing Energy Intelligence application into
a reproducible, testable and deployable machine learning system.

The existing forecasting model will be reused without retraining.

### 2. Environment

- Operating system: Linux (WSL2)
- Python: 3.12.9
- Virtual environment: .venv
- Total memory: 15 GiB
- Logical CPU cores: 22
- Local dataset size: 2.6 GB
- Forecasting artifact size: approximately 34 MB

### 3. Forecasting Model

- Model: LightGBM_Optimized
- Model version: 1.0.0
- Forecast horizon: 1 hour
- Target: electricity_kwh
- Input features: 47
- Numerical features: 43
- Categorical features: 4
- Training iterations: 2500
- Inference class: EnergyForecaster
- Artifact integrity verification: SHA-256

### 4. Target MLOps Architecture

The planned architecture includes:

- Model versioning and MLflow tracking
- Automated inference pipeline
- Automated testing with Pytest
- FastAPI inference endpoints
- Streamlit dashboard integration
- Docker containerization
- GitHub Actions CI/CD
- Model and data monitoring
- Local or cloud deployment

### 5. Dependency Management

The original application dependencies are preserved.

Dependency files:

- requirements_app.txt
- requirements_mlops.txt
- models/forecasting/requirements_inference.txt

The MLOps environment includes:

- MLflow 3.19.0
- Pytest 9.2.0
- FastAPI 0.168.4
- Pydantic 2.14.4
- HTTPX 0.29.0

No original pinned package versions were changed.

### 6. Post-Installation Validation

| Validation | Passed | Total |
|---|---:|---:|
| Environment and Runtime | 28 | 28 |
| Forecasting Regression | 17 | 17 |
| Dashboard Regression | 35 | 35 |
| Total | 80 | 80 |

All validation checks passed.

### 7. Forecasting Regression Results

Building: Lamb_assembly_Tasha

Evaluation period: 2017-10-01 to 2017-12-31

- Records: 2208
- Actual energy: 11115.57 kWh
- Predicted energy: 11378.22 kWh
- MAE: 0.684176 kWh
- RMSE: 1.457232 kWh
- Mean bias: -0.118955 kWh

Predictions and residuals matched historical reference
results within the configured numerical tolerance.

### 8. Current Limitations

- Regression testing covers one reference building.
- Dashboard regression covers six pages with default filters.
- Docker is not currently installed.
- Cloud infrastructure has not yet been configured.
- Local datasets are excluded from Git version control.
- Live meter data integration is outside the current scope.
- Full environment recreation has not yet been tested.
- Production scalability and concurrency remain untested.

### 9. Deployment Strategy

Local deployment will be maintained as a reliable demo option.

Cloud deployment feasibility will be evaluated based on
data storage, compute requirements and operational cost.

### 10. Status

MLOps architecture and environment preparation completed.

Next stage: Model Versioning & MLflow.
