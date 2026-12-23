"""Central configuration for the historical inference pipeline."""

from datetime import date
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PIPELINE_NAME = "Energy Intelligence Inference Pipeline"
PIPELINE_VERSION = "1.0.0"

EXECUTION_MODE = "Historical Inference"

MODEL_ALIAS = "champion"
FORECAST_HORIZON_HOURS = 1
TARGET_COLUMN = "electricity_kwh"

TEST_START_DATE = date(2017, 10, 1)
TEST_END_DATE = date(2017, 12, 31)

EXPECTED_FEATURE_COUNT = 47
EXPECTED_NUMERICAL_FEATURE_COUNT = 43
EXPECTED_CATEGORICAL_FEATURE_COUNT = 4

FEATURE_DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "engineered_features"
)

ANOMALY_DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "anomaly_final"
)

RISK_DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "risk_final"
)

THRESHOLD_REGISTRY_PATH = (
    ANOMALY_DATA_DIR
    / "anomaly_threshold_registry.parquet"
)

RISK_INVENTORY_PATH = (
    RISK_DATA_DIR
    / "building_risk_inventory.parquet"
)

INSPECTION_ACTION_PLAN_PATH = (
    RISK_DATA_DIR
    / "inspection_action_plan.parquet"
)

DATA_QUALITY_ACTION_PLAN_PATH = (
    RISK_DATA_DIR
    / "data_quality_action_plan.parquet"
)

REQUIRED_METADATA_COLUMNS = (
    "timestamp",
    "building_id",
    "site_id",
    "primaryspaceusage",
    "electricity_kwh",
    "electricity_imputed_flag",
    "missing_timestamp_flag",
)

FORECAST_OUTPUT_COLUMNS = (
    "timestamp",
    "building_id",
    "site_id",
    "primaryspaceusage",
    "actual_kwh",
    "predicted_kwh",
    "residual_kwh",
    "absolute_residual_kwh",
    "actual_available",
)

ANOMALY_LEVELS = (
    "Normal",
    "Warning",
    "High",
    "Critical",
)

ANOMALY_CANDIDATE_LEVELS = (
    "High",
    "Critical",
)

RISK_ASSESSMENT_SCOPE = "Historical Assessment"

LIVE_DATA_ENABLED = False
RETRAINING_ENABLED = False
PRODUCTION_DEPLOYED = False
