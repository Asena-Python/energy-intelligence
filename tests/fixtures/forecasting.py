"""Synthetic forecasting fixtures without external model services."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from mlops.registry_inference import RegistryForecaster


@pytest.fixture
def model_feature_schema():
    """Return a synthetic schema matching the model contract."""

    categorical = [
        "building_id",
        "site_id",
        "primaryspaceusage",
        "sub_primaryspaceusage",
    ]

    numerical = [
        f"synthetic_feature_{i:02d}"
        for i in range(1, 44)
    ]

    return {
        "categorical": categorical,
        "numerical": numerical,
        "feature_order": categorical + numerical,
    }


@pytest.fixture
def expected_predictions(clean_historical_data):
    """Return deterministic synthetic predictions."""

    return np.linspace(
        12.0,
        35.0,
        len(clean_historical_data),
        dtype="float64",
    )


@pytest.fixture
def mock_forecaster(
    model_feature_schema,
    expected_predictions,
):
    """Create a registry-compatible model without loading MLflow."""

    model = RegistryForecaster.__new__(
        RegistryForecaster
    )

    model.feature_order = list(
        model_feature_schema["feature_order"]
    )

    model.numerical_features = list(
        model_feature_schema["numerical"]
    )

    model.categorical_features = list(
        model_feature_schema["categorical"]
    )

    model.registry_version = "2"
    model.application_version = "1.0.0"
    model.model_name = "Synthetic_Test_Model"
    model.alias = "champion"
    model.model_uri = "mock://forecasting/2"

    model.client = Mock(
        name="mock_registry_client"
    )

    model.model = Mock(
        name="mock_prediction_backend"
    )

    model.model.predict.side_effect = (
        lambda data: expected_predictions[:len(data)].copy()
    )

    model.prepare_features = Mock(
        wraps=model.prepare_features
    )

    return model


@pytest.fixture
def synthetic_feature_data(
    clean_historical_data,
    model_feature_schema,
):
    """Return historical records with synthetic model features."""

    data = clean_historical_data.copy(deep=True)

    data["sub_primaryspaceusage"] = (
        "Synthetic Test Category"
    )

    for index, column in enumerate(
        model_feature_schema["numerical"],
        start=1,
    ):

        data[column] = np.linspace(
            float(index),
            float(index + len(data) - 1),
            len(data),
            dtype="float32",
        )

    return data


@pytest.fixture
def missing_feature_data(
    synthetic_feature_data,
    model_feature_schema,
):
    """Return input with a required feature column missing."""

    return synthetic_feature_data.drop(
        columns=[
            model_feature_schema["numerical"][0]
        ]
    )


@pytest.fixture
def missing_feature_values_data(
    synthetic_feature_data,
    model_feature_schema,
):
    """Return input with missing numerical and categorical values."""

    data = synthetic_feature_data.copy(deep=True)

    numerical = model_feature_schema["numerical"]

    data.loc[0, numerical[0]] = np.nan
    data.loc[1, numerical[1]] = np.nan
    data.loc[2, "sub_primaryspaceusage"] = None

    return data


@pytest.fixture
def infinite_feature_data(
    synthetic_feature_data,
    model_feature_schema,
):
    """Return input with positive and negative infinity."""

    data = synthetic_feature_data.copy(deep=True)

    numerical = model_feature_schema["numerical"]

    data.loc[0, numerical[0]] = np.inf
    data.loc[1, numerical[1]] = -np.inf

    return data


@pytest.fixture
def invalid_prediction_model(mock_forecaster):
    """Return a factory for controlled prediction failures."""

    def configure(failure_type):

        def predict(data):

            values = np.full(
                len(data),
                20.0,
                dtype="float64",
            )

            if failure_type == "negative":
                values[0] = -1.0

            elif failure_type == "nan":
                values[0] = np.nan

            elif failure_type == "infinite":
                values[0] = np.inf

            elif failure_type == "wrong_length":
                return values[:-1]

            elif failure_type == "wrong_shape":
                return values.reshape(-1, 1)

            elif failure_type == "exception":
                raise RuntimeError(
                    "Controlled prediction failure."
                )

            else:
                raise ValueError(
                    f"Unknown failure type: {failure_type}"
                )

            return values

        mock_forecaster.model.predict.side_effect = predict

        return mock_forecaster

    return configure
