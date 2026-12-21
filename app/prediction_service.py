"""
Energy Intelligence
Historical Forecasting Prediction Service
"""

from pathlib import Path
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

from app.model_loader import load_forecasting_model


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURE_DATA_DIR = (
    PROJECT_ROOT / "data" / "processed" / "engineered_features"
)

TEST_START_DATE = date(2017, 10, 1)
TEST_END_DATE = date(2017, 12, 31)


# ============================================================
# HISTORICAL FEATURE DATA LOADER
# ============================================================

@st.cache_data(show_spinner=False, max_entries=16)
def load_prediction_data(
    site_id,
    building_id,
    start_date,
    end_date,
    feature_order
):

    if not site_id or site_id == "All Sites":
        raise ValueError("Please select a specific site.")

    if not building_id or building_id == "All Buildings":
        raise ValueError("Please select a specific building.")

    start_date = pd.Timestamp(start_date).date()
    end_date = pd.Timestamp(end_date).date()

    if start_date > end_date:
        raise ValueError("Start date must not exceed end date.")

    if (
        start_date < TEST_START_DATE
        or end_date > TEST_END_DATE
    ):
        raise ValueError(
            "Selected dates must be within the historical test period."
        )

    file_path = FEATURE_DATA_DIR / f"{site_id}.parquet"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Feature data not found for site: {site_id}"
        )

    required_columns = list(dict.fromkeys([
        "timestamp",
        "building_id",
        "site_id",
        "electricity_kwh",
        "electricity_imputed_flag",
        "missing_timestamp_flag",
        *feature_order
    ]))

    start_timestamp = pd.Timestamp(start_date)

    end_timestamp = (
        pd.Timestamp(end_date) + pd.Timedelta(days=1)
    )

    data = pd.read_parquet(
        file_path,
        columns=required_columns,
        filters=[
            ("building_id", "==", building_id),
            ("timestamp", ">=", start_timestamp),
            ("timestamp", "<", end_timestamp)
        ]
    )

    data = (
        data
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    return data


# ============================================================
# VALID TARGET FILTERING
# ============================================================

def filter_valid_targets(data):

    target = data["electricity_kwh"]

    valid_mask = (
        target.notna()
        & np.isfinite(target)
        & (target >= 0)
        & data["electricity_imputed_flag"].eq(False)
        & data["missing_timestamp_flag"].eq(False)
    )

    return data.loc[valid_mask].copy()


# ============================================================
# FORECASTING PREDICTION PIPELINE
# ============================================================

def generate_predictions(
    site_id,
    building_id,
    start_date,
    end_date
):

    model = load_forecasting_model()

    feature_order = tuple(model.feature_order)

    data = load_prediction_data(
        site_id=site_id,
        building_id=building_id,
        start_date=start_date,
        end_date=end_date,
        feature_order=feature_order
    )

    if data.empty:
        raise ValueError(
            "No records found for the selected building and dates."
        )

    data = filter_valid_targets(data)

    if data.empty:
        raise ValueError(
            "No valid target records found for the selected period."
        )

    if data.duplicated(
        subset=["building_id", "timestamp"]
    ).any():
        raise ValueError("Duplicate hourly records detected.")

    predictions = model.predict(
        data.loc[:, list(feature_order)]
    )

    results = data[
        [
            "timestamp",
            "building_id",
            "site_id",
            "electricity_kwh"
        ]
    ].copy()

    results = results.rename(
        columns={"electricity_kwh": "actual_kwh"}
    )

    results["predicted_kwh"] = predictions

    results["residual_kwh"] = (
        results["actual_kwh"]
        - results["predicted_kwh"]
    )

    results["absolute_residual_kwh"] = (
        results["residual_kwh"].abs()
    )

    return results.reset_index(drop=True)