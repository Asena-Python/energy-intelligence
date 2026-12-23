"""Reusable synthetic historical inference fixtures."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from pipeline.contracts import PipelineRequest


@pytest.fixture
def valid_request():
    """Return a valid single-day historical request."""

    return PipelineRequest(
        site_id="Lamb",
        building_id="Lamb_assembly_Tasha",
        start_date=date(2017, 10, 1),
        end_date=date(2017, 10, 1),
    )


@pytest.fixture
def clean_historical_data(valid_request):
    """Return 24 valid synthetic hourly observations."""

    records = 24

    return pd.DataFrame({
        "timestamp": pd.date_range(
            start=valid_request.start_date,
            periods=records,
            freq="h",
        ),
        "building_id": [
            valid_request.building_id
        ] * records,
        "site_id": [
            valid_request.site_id
        ] * records,
        "primaryspaceusage": [
            "Entertainment/public assembly"
        ] * records,
        "electricity_kwh": np.linspace(
            10.0, 33.0, records
        ),
        "electricity_imputed_flag": pd.array(
            [False] * records,
            dtype="boolean",
        ),
        "missing_timestamp_flag": pd.array(
            [False] * records,
            dtype="boolean",
        ),
    })


@pytest.fixture
def mixed_quality_data(clean_historical_data):
    """Return observations with controlled quality issues."""

    data = clean_historical_data.copy(deep=True)

    # Missing consumption
    data.loc[0, "electricity_kwh"] = np.nan

    # Infinite consumption
    data.loc[1, "electricity_kwh"] = np.inf

    # Negative consumption
    data.loc[2, "electricity_kwh"] = -5.0

    # Imputed consumption
    data.loc[3, "electricity_imputed_flag"] = True

    # Missing timestamp flag
    data.loc[4, "missing_timestamp_flag"] = True

    # Unknown quality flag
    data.loc[5, "electricity_imputed_flag"] = pd.NA

    # Valid observed zero
    data.loc[6, "electricity_kwh"] = 0.0

    return data


@pytest.fixture
def missing_actual_data(clean_historical_data):
    """Return observations without available actual values."""

    data = clean_historical_data.copy(deep=True)

    data["electricity_kwh"] = np.nan

    return data


@pytest.fixture
def incomplete_hourly_data(clean_historical_data):
    """Return a historical window with two missing hours."""

    return (
        clean_historical_data
        .drop(index=[5, 12])
        .reset_index(drop=True)
    )


@pytest.fixture
def zero_consumption_data(clean_historical_data):
    """Return valid observed zero consumption."""

    data = clean_historical_data.copy(deep=True)

    data["electricity_kwh"] = 0.0

    return data
