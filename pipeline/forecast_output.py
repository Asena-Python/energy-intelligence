"""Build structured forecast outputs and residual metrics."""

import numpy as np
import pandas as pd

from pipeline.config import (
    FORECAST_OUTPUT_COLUMNS,
)


def build_forecast_output(data, predictions):
    """Combine forecasts with eligible actual consumption."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Forecast input is empty.")

    if not data.columns.is_unique:
        raise ValueError("Duplicate input columns detected.")

    required_columns = {
        "timestamp",
        "building_id",
        "site_id",
        "primaryspaceusage",
        "electricity_kwh",
        "actual_available",
    }

    missing = required_columns - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing forecast metadata: {sorted(missing)}"
        )

    if not pd.api.types.is_bool_dtype(
        data["actual_available"]
    ):
        raise TypeError(
            "Actual availability must be boolean."
        )

    if data["actual_available"].isna().any():
        raise ValueError(
            "Missing actual availability flags."
        )

    if not pd.api.types.is_datetime64_any_dtype(
        data["timestamp"]
    ):
        raise TypeError("Invalid timestamp type.")

    if data["timestamp"].isna().any():
        raise ValueError("Missing timestamps detected.")

    if data.duplicated(
        subset=["building_id", "timestamp"]
    ).any():
        raise ValueError("Duplicate forecast records.")

    if not data["timestamp"].is_monotonic_increasing:
        raise ValueError("Forecast records must be chronological.")

    predictions = np.asarray(
        predictions,
        dtype="float64",
    )

    if predictions.shape != (len(data),):
        raise ValueError("Forecast record count mismatch.")

    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite predictions detected.")

    if (predictions < 0).any():
        raise ValueError("Negative predictions detected.")

    actual = pd.to_numeric(
        data["electricity_kwh"],
        errors="raise",
    ).to_numpy(dtype="float64", na_value=np.nan)

    available = data["actual_available"].to_numpy(
        dtype=bool
    )

    valid_actuals = actual[available]

    if (
        not np.isfinite(valid_actuals).all()
        or (valid_actuals < 0).any()
    ):
        raise ValueError(
            "Invalid consumption marked as available."
        )

    # Preserve predictions for every loaded record.
    # Mask actual consumption when it is not eligible.

    actual = np.where(
        available,
        actual,
        np.nan,
    )

    residual = actual - predictions

    absolute_residual = np.abs(residual)

    if not np.isfinite(residual[available]).all():
        raise RuntimeError("Non-finite residuals detected.")

    output = data[
        [
            "timestamp",
            "building_id",
            "site_id",
            "primaryspaceusage",
        ]
    ].copy()

    output["actual_kwh"] = actual
    output["predicted_kwh"] = predictions
    output["residual_kwh"] = residual
    output["absolute_residual_kwh"] = absolute_residual
    output["actual_available"] = available

    return output.loc[
        :,
        list(FORECAST_OUTPUT_COLUMNS),
    ]


def calculate_forecast_metrics(output):
    """Calculate metrics using eligible actual records only."""

    evaluated = output.loc[
        output["actual_available"]
    ]

    total_records = len(output)

    evaluated_records = len(evaluated)

    summary = {
        "forecast_records": total_records,

        "evaluated_records": evaluated_records,

        "unevaluated_records": (
            total_records - evaluated_records
        ),

        "evaluation_coverage_pct": (
            evaluated_records / total_records * 100
            if total_records else 0.0
        ),

        "total_predicted_kwh": float(
            output["predicted_kwh"].sum()
        ),

        "evaluated_predicted_kwh": None,

        "evaluated_actual_kwh": None,

        "mae_kwh": None,

        "rmse_kwh": None,

        "mean_residual_kwh": None,

        "total_residual_kwh": None,

        "total_absolute_residual_kwh": None,

        "above_expected_records": 0,

        "below_expected_records": 0,

        "exact_match_records": 0,

        "evaluation_available": bool(
            evaluated_records
        ),
    }

    if evaluated.empty:
        return summary

    residuals = evaluated[
        "residual_kwh"
    ].to_numpy(dtype="float64")

    absolute_residuals = np.abs(residuals)

    summary.update({
        "evaluated_predicted_kwh": float(
            evaluated["predicted_kwh"].sum()
        ),

        "evaluated_actual_kwh": float(
            evaluated["actual_kwh"].sum()
        ),

        "mae_kwh": float(
            absolute_residuals.mean()
        ),

        "rmse_kwh": float(
            np.sqrt(np.mean(np.square(residuals)))
        ),

        "mean_residual_kwh": float(
            residuals.mean()
        ),

        "total_residual_kwh": float(
            residuals.sum()
        ),

        "total_absolute_residual_kwh": float(
            absolute_residuals.sum()
        ),

        "above_expected_records": int(
            (residuals > 0).sum()
        ),

        "below_expected_records": int(
            (residuals < 0).sum()
        ),

        "exact_match_records": int(
            (residuals == 0).sum()
        ),
    })

    return summary
