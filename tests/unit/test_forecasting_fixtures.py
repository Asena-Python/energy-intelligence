"""Validate synthetic forecasting fixtures."""

import numpy as np
import pandas as pd
import pytest

from pipeline.feature_preparation import (
    validate_model_schema,
    prepare_model_features,
)

from pipeline.forecasting import generate_forecasts


pytestmark = pytest.mark.unit


def test_schema_feature_count(model_feature_schema):

    assert len(
        model_feature_schema["feature_order"]
    ) == 47


def test_schema_numerical_count(model_feature_schema):

    assert len(
        model_feature_schema["numerical"]
    ) == 43


def test_schema_categorical_count(model_feature_schema):

    assert len(
        model_feature_schema["categorical"]
    ) == 4


def test_schema_unique_features(model_feature_schema):

    features = model_feature_schema["feature_order"]

    assert len(features) == len(set(features))


def test_mock_model_schema(mock_forecaster):

    features, numerical, categorical = (
        validate_model_schema(mock_forecaster)
    )

    assert len(features) == 47
    assert len(numerical) == 43
    assert len(categorical) == 4


def test_mock_model_metadata(mock_forecaster):

    metadata = mock_forecaster.get_model_info()

    assert metadata["registry_version"] == "2"
    assert metadata["input_features"] == 47
    assert metadata["numerical_features"] == 43
    assert metadata["categorical_features"] == 4
    assert metadata["model_name"] == "Synthetic_Test_Model"


def test_synthetic_feature_availability(
    synthetic_feature_data,
    model_feature_schema,
):

    assert set(
        model_feature_schema["feature_order"]
    ).issubset(synthetic_feature_data.columns)


def test_synthetic_record_count(synthetic_feature_data):

    assert len(synthetic_feature_data) == 24


def test_prepared_feature_shape(
    synthetic_feature_data,
    mock_forecaster,
):

    prepared, summary = prepare_model_features(
        synthetic_feature_data,
        mock_forecaster,
    )

    assert prepared.shape == (24, 47)
    assert summary["records_dropped"] == 0


def test_prepared_feature_order(
    synthetic_feature_data,
    mock_forecaster,
):

    prepared, _ = prepare_model_features(
        synthetic_feature_data,
        mock_forecaster,
    )

    assert list(prepared.columns) == (
        mock_forecaster.feature_order
    )


def test_prepared_feature_types(
    synthetic_feature_data,
    mock_forecaster,
):

    prepared, _ = prepare_model_features(
        synthetic_feature_data,
        mock_forecaster,
    )

    assert all(
        prepared[column].dtype == np.dtype("float64")
        for column in mock_forecaster.numerical_features
    )

    assert all(
        pd.api.types.is_object_dtype(prepared[column])
        for column in mock_forecaster.categorical_features
    )


def test_missing_feature_fixture(
    missing_feature_data,
    model_feature_schema,
):

    assert model_feature_schema["numerical"][0] not in (
        missing_feature_data.columns
    )


def test_missing_feature_values_fixture(
    missing_feature_values_data,
    mock_forecaster,
):

    prepared, summary = prepare_model_features(
        missing_feature_values_data,
        mock_forecaster,
    )

    assert prepared.isna().sum().sum() == 3

    assert summary["missing_feature_values"] == 3


def test_infinite_feature_fixture(
    infinite_feature_data,
    model_feature_schema,
):

    numerical = model_feature_schema["numerical"]

    assert np.isposinf(
        infinite_feature_data.loc[0, numerical[0]]
    )

    assert np.isneginf(
        infinite_feature_data.loc[1, numerical[1]]
    )


def test_infinite_feature_preparation(
    infinite_feature_data,
    mock_forecaster,
):

    prepared, summary = prepare_model_features(
        infinite_feature_data,
        mock_forecaster,
    )

    assert not np.isinf(
        prepared[
            mock_forecaster.numerical_features
        ].to_numpy()
    ).any()

    assert summary["missing_feature_values"] == 2


def test_expected_predictions(expected_predictions):

    assert expected_predictions.shape == (24,)
    assert expected_predictions.dtype == np.float64
    assert np.isfinite(expected_predictions).all()
    assert (expected_predictions >= 0).all()


def test_mock_forecast_equivalence(
    synthetic_feature_data,
    mock_forecaster,
    expected_predictions,
):

    predictions, metadata, features, summary = (
        generate_forecasts(
            synthetic_feature_data,
            mock_forecaster,
        )
    )

    np.testing.assert_array_equal(
        predictions,
        expected_predictions,
    )

    assert metadata["forecast_horizon_hours"] == 1
    assert features["records_dropped"] == 0
    assert summary["prediction_records"] == 24


def test_single_preparation_and_prediction(
    synthetic_feature_data,
    mock_forecaster,
):

    generate_forecasts(
        synthetic_feature_data,
        mock_forecaster,
    )

    mock_forecaster.prepare_features.assert_called_once()

    mock_forecaster.model.predict.assert_called_once()


def test_feature_fixture_mutation_isolation(
    synthetic_feature_data,
    missing_feature_values_data,
    infinite_feature_data,
    model_feature_schema,
):

    numerical = model_feature_schema["numerical"]

    assert synthetic_feature_data[
        numerical
    ].notna().all().all()

    assert np.isfinite(
        synthetic_feature_data[numerical].to_numpy()
    ).all()


@pytest.mark.parametrize(
    "failure_type, expected_message",
    [
        ("negative", "Negative energy forecasts"),
        ("nan", "Non-finite forecast values"),
        ("infinite", "Non-finite forecast values"),
        ("wrong_length", "Unexpected forecast output shape"),
        ("wrong_shape", "Unexpected forecast output shape"),
        ("exception", "Controlled prediction failure"),
    ],
)
def test_invalid_prediction_fixture(
    synthetic_feature_data,
    invalid_prediction_model,
    failure_type,
    expected_message,
):

    model = invalid_prediction_model(failure_type)

    with pytest.raises(
        RuntimeError,
        match=expected_message,
    ):

        generate_forecasts(
            synthetic_feature_data,
            model,
        )
