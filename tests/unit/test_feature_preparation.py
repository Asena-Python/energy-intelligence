"""Unit tests for model-ready feature preparation."""

import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from pipeline.feature_preparation import (
    validate_feature_input,
    prepare_model_features,
)


pytestmark = pytest.mark.unit


def test_valid_feature_input(
    synthetic_feature_data,
    mock_forecaster,
):

    features, numerical, categorical = validate_feature_input(
        synthetic_feature_data,
        mock_forecaster,
    )

    assert len(features) == 47
    assert len(numerical) == 43
    assert len(categorical) == 4


@pytest.mark.parametrize(
    "value",
    [None, [], {}, "data", 123],
)
def test_invalid_input_type(mock_forecaster, value):

    with pytest.raises(
        TypeError,
        match="Input must be a pandas DataFrame",
    ):

        validate_feature_input(value, mock_forecaster)


def test_empty_feature_input(
    synthetic_feature_data,
    mock_forecaster,
):

    with pytest.raises(
        ValueError,
        match="Feature input is empty",
    ):

        validate_feature_input(
            synthetic_feature_data.iloc[:0],
            mock_forecaster,
        )


def test_duplicate_input_columns(
    synthetic_feature_data,
    mock_forecaster,
):

    data = pd.concat(
        [
            synthetic_feature_data,
            synthetic_feature_data[["building_id"]],
        ],
        axis=1,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate input columns detected",
    ):

        validate_feature_input(data, mock_forecaster)


@pytest.mark.parametrize(
    "column",
    [
        "building_id",
        "site_id",
        "primaryspaceusage",
        "sub_primaryspaceusage",
        "synthetic_feature_01",
        "synthetic_feature_43",
    ],
)
def test_missing_model_features(
    synthetic_feature_data,
    mock_forecaster,
    column,
):

    data = synthetic_feature_data.drop(columns=[column])

    with pytest.raises(
        ValueError,
        match="Missing model features",
    ):

        validate_feature_input(data, mock_forecaster)


def test_valid_feature_preparation(
    synthetic_feature_data,
    mock_forecaster,
):

    prepared, summary = prepare_model_features(
        synthetic_feature_data,
        mock_forecaster,
    )

    assert prepared.shape == (24, 47)
    assert summary["input_records"] == 24
    assert summary["prepared_records"] == 24
    assert summary["records_dropped"] == 0


def test_feature_order_preserved(
    synthetic_feature_data,
    mock_forecaster,
):

    prepared, _ = prepare_model_features(
        synthetic_feature_data,
        mock_forecaster,
    )

    assert prepared.columns.tolist() == (
        list(mock_forecaster.feature_order)
    )


def test_shuffled_input_columns(
    synthetic_feature_data,
    mock_forecaster,
):

    data = synthetic_feature_data.sample(
        frac=1,
        axis=1,
        random_state=42,
    )

    prepared, _ = prepare_model_features(
        data,
        mock_forecaster,
    )

    assert prepared.columns.tolist() == (
        list(mock_forecaster.feature_order)
    )


def test_extra_columns_excluded(
    synthetic_feature_data,
    mock_forecaster,
):

    data = synthetic_feature_data.copy()

    data["unused_feature"] = 999

    prepared, _ = prepare_model_features(
        data,
        mock_forecaster,
    )

    assert "unused_feature" not in prepared.columns
    assert prepared.shape == (24, 47)


def test_numerical_feature_types(
    synthetic_feature_data,
    mock_forecaster,
):

    prepared, _ = prepare_model_features(
        synthetic_feature_data,
        mock_forecaster,
    )

    for column in mock_forecaster.numerical_features:

        assert prepared[column].dtype == np.dtype("float64")


def test_categorical_feature_types(
    synthetic_feature_data,
    mock_forecaster,
):

    prepared, _ = prepare_model_features(
        synthetic_feature_data,
        mock_forecaster,
    )

    for column in mock_forecaster.categorical_features:

        assert pd.api.types.is_object_dtype(
            prepared[column]
        )


def test_numerical_values_preserved(
    synthetic_feature_data,
    mock_forecaster,
):

    prepared, _ = prepare_model_features(
        synthetic_feature_data,
        mock_forecaster,
    )

    for column in mock_forecaster.numerical_features:

        np.testing.assert_array_equal(
            prepared[column].to_numpy(),
            synthetic_feature_data[column]
            .astype("float64")
            .to_numpy(),
        )


def test_categorical_values_preserved(
    synthetic_feature_data,
    mock_forecaster,
):

    prepared, _ = prepare_model_features(
        synthetic_feature_data,
        mock_forecaster,
    )

    for column in mock_forecaster.categorical_features:

        assert prepared[column].tolist() == (
            synthetic_feature_data[column].tolist()
        )


def test_non_default_index_preserved(
    synthetic_feature_data,
    mock_forecaster,
):

    data = synthetic_feature_data.copy()

    data.index = pd.Index(
        range(100, 124),
        name="record_id",
    )

    prepared, summary = prepare_model_features(
        data,
        mock_forecaster,
    )

    assert prepared.index.equals(data.index)
    assert summary["record_index_preserved"] is True


def test_missing_feature_values_preserved(
    missing_feature_values_data,
    mock_forecaster,
):

    prepared, summary = prepare_model_features(
        missing_feature_values_data,
        mock_forecaster,
    )

    assert prepared.isna().sum().sum() == 3

    assert summary["missing_feature_values"] == 3
    assert summary["records_with_missing_features"] == 3
    assert summary["features_with_missing_values"] == 3
    assert summary["records_dropped"] == 0


def test_missing_values_by_feature(
    missing_feature_values_data,
    mock_forecaster,
):

    _, summary = prepare_model_features(
        missing_feature_values_data,
        mock_forecaster,
    )

    assert summary["missing_values_by_feature"] == {
        "synthetic_feature_01": 1,
        "synthetic_feature_02": 1,
        "sub_primaryspaceusage": 1,
    }


def test_infinite_features_converted_to_missing(
    infinite_feature_data,
    mock_forecaster,
):

    prepared, summary = prepare_model_features(
        infinite_feature_data,
        mock_forecaster,
    )

    numerical = list(mock_forecaster.numerical_features)

    assert not np.isinf(
        prepared[numerical].to_numpy()
    ).any()

    assert summary["missing_feature_values"] == 2
    assert summary["infinite_values_remaining"] == 0
    assert summary["records_dropped"] == 0


def test_overlapping_missing_values_accounting(
    synthetic_feature_data,
    mock_forecaster,
):

    data = synthetic_feature_data.copy()

    data.loc[0, "synthetic_feature_01"] = np.nan
    data.loc[0, "synthetic_feature_02"] = np.nan
    data.loc[1, "synthetic_feature_01"] = np.nan

    _, summary = prepare_model_features(
        data,
        mock_forecaster,
    )

    assert summary["missing_feature_values"] == 3
    assert summary["records_with_missing_features"] == 2
    assert summary["features_with_missing_values"] == 2

    assert summary["missing_values_by_feature"] == {
        "synthetic_feature_01": 2,
        "synthetic_feature_02": 1,
    }


def test_all_missing_numerical_feature(
    synthetic_feature_data,
    mock_forecaster,
):

    data = synthetic_feature_data.copy()

    data["synthetic_feature_01"] = np.nan

    prepared, summary = prepare_model_features(
        data,
        mock_forecaster,
    )

    assert prepared["synthetic_feature_01"].isna().all()

    assert summary["missing_feature_values"] == 24
    assert summary["records_with_missing_features"] == 24
    assert summary["features_with_missing_values"] == 1
    assert summary["records_dropped"] == 0


def test_single_record_preparation(
    synthetic_feature_data,
    mock_forecaster,
):

    data = synthetic_feature_data.iloc[[0]].copy()

    prepared, summary = prepare_model_features(
        data,
        mock_forecaster,
    )

    assert prepared.shape == (1, 47)
    assert summary["prepared_records"] == 1


def test_preparation_called_once(
    synthetic_feature_data,
    mock_forecaster,
):

    prepare_model_features(
        synthetic_feature_data,
        mock_forecaster,
    )

    mock_forecaster.prepare_features.assert_called_once()

    assert (
        mock_forecaster.prepare_features.call_args.args[0]
        is synthetic_feature_data
    )


def test_invalid_input_rejected_before_preparation(
    missing_feature_data,
    mock_forecaster,
):

    with pytest.raises(
        ValueError,
        match="Missing model features",
    ):

        prepare_model_features(
            missing_feature_data,
            mock_forecaster,
        )

    mock_forecaster.prepare_features.assert_not_called()


@pytest.mark.parametrize(
    "failure, message",
    [
        ("order", "Unexpected prepared feature order"),
        ("shape", "Unexpected prepared feature shape"),
        ("index", "Prepared feature index changed"),
        ("numerical_dtype", "Unexpected numerical feature types"),
        ("categorical_dtype", "Unexpected categorical feature types"),
        ("infinite", "Infinite prepared features detected"),
    ],
)
def test_invalid_prepared_output(
    synthetic_feature_data,
    mock_forecaster,
    failure,
    message,
):

    prepared = mock_forecaster.prepare_features(
        synthetic_feature_data
    ).copy(deep=True)

    numerical = mock_forecaster.numerical_features[0]
    categorical = mock_forecaster.categorical_features[0]

    if failure == "order":

        prepared = prepared.iloc[:, ::-1]

    elif failure == "shape":

        prepared = prepared.iloc[:-1]

    elif failure == "index":

        prepared.index = pd.RangeIndex(100, 124)

    elif failure == "numerical_dtype":

        prepared[numerical] = (
            prepared[numerical].astype("float32")
        )

    elif failure == "categorical_dtype":

        prepared[categorical] = (
            prepared[categorical].astype("string")
        )

    elif failure == "infinite":

        prepared.loc[0, numerical] = np.inf

    mock_forecaster.prepare_features = Mock(
        return_value=prepared
    )

    with pytest.raises(RuntimeError, match=message):

        prepare_model_features(
            synthetic_feature_data,
            mock_forecaster,
        )


def test_preparation_failure_propagates(
    synthetic_feature_data,
    mock_forecaster,
):

    mock_forecaster.prepare_features = Mock(
        side_effect=ValueError(
            "Controlled preparation failure"
        )
    )

    with pytest.raises(
        ValueError,
        match="Controlled preparation failure",
    ):

        prepare_model_features(
            synthetic_feature_data,
            mock_forecaster,
        )


def test_clean_feature_summary(
    synthetic_feature_data,
    mock_forecaster,
):

    _, summary = prepare_model_features(
        synthetic_feature_data,
        mock_forecaster,
    )

    assert summary == {
        "registry_version": str(
            mock_forecaster.registry_version
        ),
        "input_records": 24,
        "prepared_records": 24,
        "feature_count": 47,
        "numerical_feature_count": 43,
        "categorical_feature_count": 4,
        "feature_order_validated": True,
        "record_index_preserved": True,
        "missing_feature_values": 0,
        "records_with_missing_features": 0,
        "features_with_missing_values": 0,
        "missing_values_by_feature": {},
        "infinite_values_remaining": 0,
        "records_dropped": 0,
        "feature_regeneration_performed": False,
    }


@pytest.mark.parametrize(
    "fixture_name",
    [
        "synthetic_feature_data",
        "missing_feature_values_data",
        "infinite_feature_data",
    ],
)
def test_summary_json_compatibility(
    request,
    mock_forecaster,
    fixture_name,
):

    data = request.getfixturevalue(fixture_name)

    _, summary = prepare_model_features(
        data,
        mock_forecaster,
    )

    encoded = json.dumps(
        summary,
        allow_nan=False,
    )

    assert json.loads(encoded) == summary


def test_input_data_not_mutated(
    synthetic_feature_data,
    mock_forecaster,
):

    original = synthetic_feature_data.copy(deep=True)

    prepare_model_features(
        synthetic_feature_data,
        mock_forecaster,
    )

    pd.testing.assert_frame_equal(
        synthetic_feature_data,
        original,
    )


def test_prepared_data_independent(
    synthetic_feature_data,
    mock_forecaster,
):

    original = synthetic_feature_data.copy(deep=True)

    prepared, _ = prepare_model_features(
        synthetic_feature_data,
        mock_forecaster,
    )

    prepared.loc[0, "synthetic_feature_01"] = -999

    pd.testing.assert_frame_equal(
        synthetic_feature_data,
        original,
    )


def test_preparation_deterministic(
    synthetic_feature_data,
    mock_forecaster,
):

    first, first_summary = prepare_model_features(
        synthetic_feature_data,
        mock_forecaster,
    )

    second, second_summary = prepare_model_features(
        synthetic_feature_data,
        mock_forecaster,
    )

    pd.testing.assert_frame_equal(first, second)

    assert first_summary == second_summary
