"""Central MLflow configuration for Energy Intelligence."""

import os
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROJECT_NAME = "Energy Intelligence"

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000",
)

REGISTRY_URI = os.getenv(
    "MLFLOW_REGISTRY_URI",
    TRACKING_URI,
)

EXPERIMENT_NAME = "Energy Intelligence - Forecasting"

REGISTERED_MODEL_NAME = "EnergyIntelligenceForecasting"

MODEL_NAME = "LightGBM_Optimized"

MODEL_VERSION = "1.0.0"

MODEL_DIR = PROJECT_ROOT / "models" / "forecasting"

REPORTS_DIR = PROJECT_ROOT / "reports" / "modeling"

MLOPS_REPORTS_DIR = PROJECT_ROOT / "reports" / "mlops"


def configure_mlflow() -> MlflowClient:
    """Configure tracking and registry connections."""

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(REGISTRY_URI)

    return MlflowClient(
        tracking_uri=TRACKING_URI,
        registry_uri=REGISTRY_URI,
    )
