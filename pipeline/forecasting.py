"""Forecasting integration for the historical inference pipeline."""

import numpy as np

from pipeline.config import (
    MODEL_ALIAS,
    FORECAST_HORIZON_HOURS,
    TARGET_COLUMN,
)

from pipeline.feature_preparation import (
    prepare_model_features,
    validate_model_schema,
)

from mlops.registry_inference import RegistryForecaster


def initialize_forecaster():
    """Load and pin the current registered champion model."""

    model = RegistryForecaster(alias=MODEL_ALIAS)

    validate_model_schema(model)

    return model


def generate_forecasts(data, model):
    """Generate forecasts using validated model-ready features."""

    prepared, feature_summary = prepare_model_features(
        data,
        model,
    )

    # Features have already been prepared and validated.
    # Call the loaded MLflow model directly to avoid
    # repeating the registry-level preparation step.

    predictions = np.asarray(
        model.model.predict(prepared),
        dtype="float64",
    )

    if predictions.shape != (len(prepared),):
        raise RuntimeError(
            "Unexpected forecast output shape."
        )

    if not np.isfinite(predictions).all():
        raise RuntimeError(
            "Non-finite forecast values detected."
        )

    if (predictions < 0).any():
        raise RuntimeError(
            "Negative energy forecasts detected."
        )

    model_metadata = dict(
        model.get_model_info()
    )

    model_metadata.update({
        "forecast_horizon_hours": FORECAST_HORIZON_HOURS,
        "target_column": TARGET_COLUMN,
    })

    forecast_summary = {
        "registry_version": str(model.registry_version),

        "input_records": len(data),

        "prepared_records": len(prepared),

        "prediction_records": len(predictions),

        "forecast_horizon_hours": FORECAST_HORIZON_HOURS,

        "prediction_unit": "kWh",

        "minimum_prediction_kwh": float(
            predictions.min()
        ),

        "maximum_prediction_kwh": float(
            predictions.max()
        ),

        "mean_prediction_kwh": float(
            predictions.mean()
        ),

        "zero_prediction_records": int(
            (predictions == 0).sum()
        ),

        "negative_prediction_records": int(
            (predictions < 0).sum()
        ),

        "nonfinite_prediction_records": int(
            (~np.isfinite(predictions)).sum()
        ),

        "records_dropped": (
            len(data) - len(predictions)
        ),

        "registry_preparation_repeated": False,

        "retraining_performed": False,
    }

    return (
        predictions,
        model_metadata,
        feature_summary,
        forecast_summary,
    )
