"""Deterministic anomaly detection and event fixtures."""

import numpy as np
import pandas as pd
import pytest

from pipeline.forecast_output import build_forecast_output


@pytest.fixture
def synthetic_threshold_registry(valid_request):
    """Return deterministic building-level thresholds."""

    return pd.DataFrame({
        "building_id": [valid_request.building_id],
        "site_id": [valid_request.site_id],
        "warning_threshold_kwh": [2.0],
        "high_threshold_kwh": [5.0],
        "critical_threshold_kwh": [10.0],
        "threshold_source": ["Building-Level Quantile"],
        "calibration_confidence": ["Standard"],
        "critical_threshold_low_support": [False],
    })


@pytest.fixture
def missing_threshold_registry(
    synthetic_threshold_registry,
):
    """Return thresholds for an unrelated building."""

    registry = synthetic_threshold_registry.copy(deep=True)

    registry["building_id"] = "Synthetic_Other_Building"

    return registry


@pytest.fixture
def zero_threshold_registry(
    synthetic_threshold_registry,
):
    """Return valid zero warning and high thresholds."""

    registry = synthetic_threshold_registry.copy(deep=True)

    registry["warning_threshold_kwh"] = 0.0
    registry["high_threshold_kwh"] = 0.0

    return registry


@pytest.fixture
def invalid_threshold_registry(
    synthetic_threshold_registry,
):
    """Return a factory for invalid threshold registries."""

    def create(failure_type):

        registry = synthetic_threshold_registry.copy(deep=True)

        if failure_type == "negative":

            registry["warning_threshold_kwh"] = -1.0

        elif failure_type == "infinite":

            registry["high_threshold_kwh"] = np.inf

        elif failure_type == "missing":

            registry["high_threshold_kwh"] = np.nan

        elif failure_type == "invalid_order":

            registry["warning_threshold_kwh"] = 8.0

        elif failure_type == "duplicate":

            registry = pd.concat(
                [registry, registry],
                ignore_index=True,
            )

        elif failure_type == "wrong_site":

            registry["site_id"] = "Synthetic_Other_Site"

        else:

            raise ValueError(
                f"Unknown failure type: {failure_type}"
            )

        return registry

    return create


@pytest.fixture
def forecast_fixture_factory(clean_historical_data):
    """Build forecast outputs with controlled residuals."""

    def create(residuals, unavailable_indices=()):

        data = clean_historical_data.copy(deep=True)

        residuals = np.asarray(
            residuals,
            dtype="float64",
        )

        if residuals.shape != (len(data),):

            raise ValueError(
                "Expected exactly 24 residual values."
            )

        predictions = np.full(
            len(data),
            20.0,
            dtype="float64",
        )

        data["electricity_kwh"] = (
            predictions + residuals
        )

        data["actual_available"] = True

        for index in unavailable_indices:

            data.loc[index, "electricity_kwh"] = np.nan

            data.loc[index, "actual_available"] = False

        return build_forecast_output(
            data,
            predictions,
        )

    return create


@pytest.fixture
def normal_forecasts(forecast_fixture_factory):
    """Return a full day without anomalies."""

    return forecast_fixture_factory(
        np.zeros(24)
    )


@pytest.fixture
def severity_boundary_forecasts(
    forecast_fixture_factory,
):
    """Return residuals around all severity boundaries."""

    residuals = np.zeros(24)

    residuals[:14] = [
        0.0,
        1.0,
        2.0,
        2.1,
        5.0,
        5.1,
        10.0,
        10.1,
        -2.0,
        -2.1,
        -5.0,
        -5.1,
        -10.0,
        -10.1,
    ]

    return forecast_fixture_factory(residuals)


@pytest.fixture
def mixed_anomaly_forecasts(
    forecast_fixture_factory,
):
    """Return consecutive, interrupted and directional events."""

    residuals = np.zeros(24)

    residuals[0] = 6.0
    residuals[1] = 12.0

    residuals[3] = 7.0
    residuals[4] = -8.0

    residuals[8] = -12.0
    residuals[9] = -7.0

    residuals[12] = 3.0

    residuals[23] = 11.0

    return forecast_fixture_factory(residuals)


@pytest.fixture
def persistent_anomaly_forecasts(
    forecast_fixture_factory,
):
    """Return a continuous 24-hour critical anomaly."""

    return forecast_fixture_factory(
        np.full(24, 12.0)
    )


@pytest.fixture
def partially_unavailable_forecasts(
    forecast_fixture_factory,
):
    """Return forecasts with three unavailable actual values."""

    return forecast_fixture_factory(
        np.full(24, 12.0),
        unavailable_indices=[0, 5, 23],
    )


@pytest.fixture
def unavailable_actual_forecasts(
    forecast_fixture_factory,
):
    """Return forecasts without eligible observed consumption."""

    return forecast_fixture_factory(
        np.zeros(24),
        unavailable_indices=range(24),
    )
