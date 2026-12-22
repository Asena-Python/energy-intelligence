"""Building-level historical forecasting analytics."""

from datetime import date

import numpy as np
import pandas as pd

from app.prediction_service import generate_predictions


FORECAST_COLUMNS = (
    "timestamp",
    "building_id",
    "actual_kwh",
    "predicted_kwh",
    "residual_kwh",
    "absolute_residual_kwh",
)


# ============================================================
# FORECAST DATE VALIDATION
# ============================================================

def validate_forecast_period(start_date, end_date):
    """Validate the historical forecasting period."""

    if not isinstance(start_date, date):
        raise TypeError("Invalid start date.")

    if not isinstance(end_date, date):
        raise TypeError("Invalid end date.")

    if start_date > end_date:
        raise ValueError("Start date must precede end date.")

    return ((end_date - start_date).days + 1) * 24


# ============================================================
# FORECAST DATA VALIDATION
# ============================================================

def validate_building_forecast(
    data,
    building_id,
    start_date,
    end_date,
):
    """Validate selected building forecast records."""

    expected_hours = validate_forecast_period(
        start_date,
        end_date,
    )

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Forecast data must be a DataFrame.")

    if not data.columns.is_unique:
        raise ValueError("Duplicate forecast columns.")

    missing = set(FORECAST_COLUMNS) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing forecast columns: {sorted(missing)}"
        )

    if data.empty:
        return data.copy()

    result = data.copy()

    result["timestamp"] = pd.to_datetime(
        result["timestamp"],
        errors="raise",
    )

    if result["timestamp"].isna().any():
        raise ValueError("Missing forecast timestamps.")

    if not result["timestamp"].is_unique:
        raise ValueError("Duplicate forecast timestamps.")

    if not result["building_id"].eq(building_id).all():
        raise ValueError("Forecast building mismatch.")

    timestamps = result["timestamp"]

    if (
        timestamps.dt.date.min() < start_date
        or timestamps.dt.date.max() > end_date
    ):
        raise ValueError("Forecast dates outside selected period.")

    if not timestamps.eq(timestamps.dt.floor("h")).all():
        raise ValueError("Non-hourly forecast timestamps.")

    if len(result) > expected_hours:
        raise ValueError("Unexpected forecast record count.")

    numeric_columns = [
        "actual_kwh",
        "predicted_kwh",
        "residual_kwh",
        "absolute_residual_kwh",
    ]

    for column in numeric_columns:

        result[column] = pd.to_numeric(
            result[column],
            errors="raise",
        )

        if not np.isfinite(result[column]).all():
            raise ValueError(
                f"Non-finite forecast values: {column}"
            )

    actual = result["actual_kwh"]
    predicted = result["predicted_kwh"]
    residual = result["residual_kwh"]
    absolute_residual = result["absolute_residual_kwh"]

    if actual.lt(0).any() or predicted.lt(0).any():
        raise ValueError("Negative electricity consumption.")

    if not np.allclose(
        residual,
        actual - predicted,
        atol=1e-5,
        rtol=1e-6,
    ):
        raise ValueError("Forecast residual mismatch.")

    if not np.allclose(
        absolute_residual,
        np.abs(residual),
        atol=1e-5,
        rtol=1e-6,
    ):
        raise ValueError("Absolute residual mismatch.")

    return result.sort_values(
        "timestamp"
    ).reset_index(drop=True)


# ============================================================
# FORECAST PERFORMANCE SUMMARY
# ============================================================

def calculate_building_forecast_summary(
    data,
    building_id,
    start_date,
    end_date,
):
    """Calculate selected-period forecasting metrics."""

    expected_hours = validate_forecast_period(
        start_date,
        end_date,
    )

    validated = validate_building_forecast(
        data,
        building_id,
        start_date,
        end_date,
    )

    available_hours = len(validated)

    summary = {
        "building_id": building_id,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "expected_hours": expected_hours,
        "available_hours": available_hours,
        "missing_hours": expected_hours - available_hours,
        "forecast_coverage_pct":
            available_hours / expected_hours * 100,
        "forecast_available": available_hours > 0,
        "actual_energy_kwh": None,
        "predicted_energy_kwh": None,
        "mae_kwh": None,
        "rmse_kwh": None,
        "mean_bias_kwh": None,
        "energy_deviation_kwh": None,
        "energy_deviation_pct": None,
        "forecast_scope":
            "Historical One-Hour-Ahead Evaluation",
    }

    if validated.empty:
        return summary

    actual = validated["actual_kwh"].to_numpy(
        dtype=np.float64
    )

    predicted = validated["predicted_kwh"].to_numpy(
        dtype=np.float64
    )

    residual = actual - predicted

    actual_energy = float(actual.sum())
    predicted_energy = float(predicted.sum())

    deviation = actual_energy - predicted_energy

    summary.update({
        "actual_energy_kwh": actual_energy,
        "predicted_energy_kwh": predicted_energy,
        "mae_kwh":
            float(np.mean(np.abs(residual))),
        "rmse_kwh":
            float(np.sqrt(np.mean(np.square(residual)))),
        "mean_bias_kwh":
            float(np.mean(residual)),
        "energy_deviation_kwh": deviation,
        "energy_deviation_pct": (
            deviation / actual_energy * 100
            if actual_energy > 0
            else None
        ),
    })

    return summary


# ============================================================
# BUILDING FORECAST SERVICE
# ============================================================

def get_building_forecast(
    detail,
    start_date,
    end_date,
):
    """Retrieve and summarize selected building predictions."""

    validate_forecast_period(
        start_date,
        end_date,
    )

    building_id = detail["building_id"]
    site_id = detail["profile"]["site_id"]

    try:

        predictions = generate_predictions(
            site_id=site_id,
            building_id=building_id,
            start_date=start_date,
            end_date=end_date,
        )

    except ValueError as error:

        expected_no_data_errors = {
            "No records found for the selected building and dates.",
            "No valid target records found for the selected period.",
        }

        if str(error) not in expected_no_data_errors:
            raise

        predictions = pd.DataFrame(
            columns=[
                "timestamp",
                "building_id",
                "site_id",
                "actual_kwh",
                "predicted_kwh",
                "residual_kwh",
                "absolute_residual_kwh",
            ]
        )

    predictions = validate_building_forecast(
        predictions,
        building_id,
        start_date,
        end_date,
    )

    summary = calculate_building_forecast_summary(
        predictions,
        building_id,
        start_date,
        end_date,
    )

    return {
        "building_id": building_id,
        "site_id": site_id,
        "predictions": predictions,
        "summary": summary,
    }
