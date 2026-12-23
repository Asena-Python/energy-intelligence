"""Unit tests for registered model initialization and forecasting."""

import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pipeline.config import MODEL_ALIAS
from pipeline.forecasting import (
    initialize_forecaster,
    generate_forecasts,
)


pytestmark = pytest.mark.unit


def test_initialize_forecaster(mock_forecaster):
    with patch(
        "pipeline.forecasting.RegistryForecaster",
        return_value=mock_forecaster,
    ) as constructor:

        result = initialize_forecaster()

        constructor.assert_called_once_with(alias=MODEL_ALIAS)
        assert result is mock_forecaster


def test_initialize_invalid_schema(mock_forecaster):
    mock_forecaster.feature_order = (
        mock_forecaster.feature_order[:-1]
    )

    with patch(
        "pipeline.forecasting.RegistryForecaster",
        return_value=mock_forecaster,
    ):
        with pytest.raises(
            ValueError,
            match="Unexpected model feature count",
        ):
            initialize_forecaster()


def test_initialization_failure():
    with patch(
        "pipeline.forecasting.RegistryForecaster",
        side_effect=RuntimeError("Registry unavailable"),
    ):
        with pytest.raises(
            RuntimeError,
            match="Registry unavailable",
        ):
            initialize_forecaster()


def test_forecast_predictions(
    synthetic_feature_data,
    mock_forecaster,
    expected_predictions,
):
    predictions, _, _, _ = generate_forecasts(
        synthetic_feature_data,
        mock_forecaster,
    )

    np.testing.assert_array_equal(
        predictions,
        expected_predictions,
    )

    assert predictions.shape == (24,)
    assert predictions.dtype == np.float64


def test_forecast_metadata(
    synthetic_feature_data,
    mock_forecaster,
):
    _, metadata, _, _ = generate_forecasts(
        synthetic_feature_data,
        mock_forecaster,
    )

    assert metadata["forecast_horizon_hours"] == 1
    assert metadata["target_column"] == "electricity_kwh"

    assert str(metadata["registry_version"]) == str(
        mock_forecaster.registry_version
    )


def test_forecast_summary(
    synthetic_feature_data,
    mock_forecaster,
    expected_predictions,
):
    _, _, features, summary = generate_forecasts(
        synthetic_feature_data,
        mock_forecaster,
    )

    assert summary == {
        "registry_version": str(
            mock_forecaster.registry_version
        ),
        "input_records": 24,
        "prepared_records": 24,
        "prediction_records": 24,
        "forecast_horizon_hours": 1,
        "prediction_unit": "kWh",
        "minimum_prediction_kwh": float(
            expected_predictions.min()
        ),
        "maximum_prediction_kwh": float(
            expected_predictions.max()
        ),
        "mean_prediction_kwh": float(
            expected_predictions.mean()
        ),
        "zero_prediction_records": 0,
        "negative_prediction_records": 0,
        "nonfinite_prediction_records": 0,
        "records_dropped": 0,
        "registry_preparation_repeated": False,
        "retraining_performed": False,
    }

    assert features["feature_count"] == 47


def test_preparation_and_prediction_called_once(
    synthetic_feature_data,
    mock_forecaster,
):
    generate_forecasts(
        synthetic_feature_data,
        mock_forecaster,
    )

    mock_forecaster.prepare_features.assert_called_once()
    mock_forecaster.model.predict.assert_called_once()

    prepared = (
        mock_forecaster.model.predict.call_args.args[0]
    )

    assert prepared.shape == (24, 47)
    assert prepared.columns.tolist() == list(
        mock_forecaster.feature_order
    )


@pytest.mark.parametrize(
    "failure, message",
    [
        ("negative", "Negative energy forecasts"),
        ("nan", "Non-finite forecast values"),
        ("positive_inf", "Non-finite forecast values"),
        ("negative_inf", "Non-finite forecast values"),
        ("short", "Unexpected forecast output shape"),
        ("long", "Unexpected forecast output shape"),
        ("matrix", "Unexpected forecast output shape"),
        ("scalar", "Unexpected forecast output shape"),
        ("empty", "Unexpected forecast output shape"),
    ],
)
def test_invalid_prediction_output(
    synthetic_feature_data,
    mock_forecaster,
    failure,
    message,
):
    values = np.ones(24, dtype="float64")

    if failure == "negative":
        values[0] = -1
    elif failure == "nan":
        values[0] = np.nan
    elif failure == "positive_inf":
        values[0] = np.inf
    elif failure == "negative_inf":
        values[0] = -np.inf
    elif failure == "short":
        values = values[:-1]
    elif failure == "long":
        values = np.ones(25)
    elif failure == "matrix":
        values = values.reshape(24, 1)
    elif failure == "scalar":
        values = 1.0
    elif failure == "empty":
        values = np.array([])

    mock_forecaster.model.predict.side_effect = None
    mock_forecaster.model.predict.return_value = values

    with pytest.raises(RuntimeError, match=message):
        generate_forecasts(
            synthetic_feature_data,
            mock_forecaster,
        )


def test_prediction_failure_propagates(
    synthetic_feature_data,
    mock_forecaster,
):
    mock_forecaster.model.predict.side_effect = (
        RuntimeError("Controlled prediction failure")
    )

    with pytest.raises(
        RuntimeError,
        match="Controlled prediction failure",
    ):
        generate_forecasts(
            synthetic_feature_data,
            mock_forecaster,
        )


def test_invalid_features_prevent_prediction(
    missing_feature_data,
    mock_forecaster,
):
    with pytest.raises(
        ValueError,
        match="Missing model features",
    ):
        generate_forecasts(
            missing_feature_data,
            mock_forecaster,
        )

    mock_forecaster.model.predict.assert_not_called()


@pytest.mark.parametrize(
    "fixture_name",
    [
        "missing_feature_values_data",
        "infinite_feature_data",
    ],
)
def test_forecast_with_missing_features(
    request,
    mock_forecaster,
    fixture_name,
):
    data = request.getfixturevalue(fixture_name)

    predictions, _, features, summary = generate_forecasts(
        data,
        mock_forecaster,
    )

    assert len(predictions) == len(data)
    assert features["missing_feature_values"] > 0
    assert summary["records_dropped"] == 0


def test_zero_forecasts(
    synthetic_feature_data,
    mock_forecaster,
):
    mock_forecaster.model.predict.side_effect = None
    mock_forecaster.model.predict.return_value = np.zeros(24)

    predictions, _, _, summary = generate_forecasts(
        synthetic_feature_data,
        mock_forecaster,
    )

    assert (predictions == 0).all()
    assert summary["zero_prediction_records"] == 24
    assert summary["minimum_prediction_kwh"] == 0
    assert summary["maximum_prediction_kwh"] == 0
    assert summary["mean_prediction_kwh"] == 0


def test_single_record_forecast(
    synthetic_feature_data,
    mock_forecaster,
):
    data = synthetic_feature_data.iloc[[0]]

    predictions, _, _, summary = generate_forecasts(
        data,
        mock_forecaster,
    )

    assert predictions.shape == (1,)
    assert summary["prediction_records"] == 1


def test_forecast_json_compatibility(
    synthetic_feature_data,
    mock_forecaster,
):
    _, metadata, features, summary = generate_forecasts(
        synthetic_feature_data,
        mock_forecaster,
    )

    for item in (metadata, features, summary):
        assert json.loads(
            json.dumps(item, allow_nan=False)
        ) == item


def test_forecast_input_not_mutated(
    synthetic_feature_data,
    mock_forecaster,
):
    original = synthetic_feature_data.copy(deep=True)

    generate_forecasts(
        synthetic_feature_data,
        mock_forecaster,
    )

    pd.testing.assert_frame_equal(
        synthetic_feature_data,
        original,
    )


def test_forecast_deterministic(
    synthetic_feature_data,
    mock_forecaster,
):
    first = generate_forecasts(
        synthetic_feature_data,
        mock_forecaster,
    )

    second = generate_forecasts(
        synthetic_feature_data,
        mock_forecaster,
    )

    np.testing.assert_array_equal(first[0], second[0])
    assert first[1:] == second[1:]
