"""Unit tests for structured forecast output validation."""

import numpy as np
import pandas as pd
import pytest

from pipeline.config import FORECAST_OUTPUT_COLUMNS
from pipeline.data_quality import assess_data_quality
from pipeline.forecast_output import build_forecast_output


pytestmark = pytest.mark.unit


@pytest.fixture
def forecast_input(clean_historical_data, valid_request):
    data, _ = assess_data_quality(
        clean_historical_data,
        valid_request,
    )
    return data


def test_output_schema(forecast_input):
    output = build_forecast_output(
        forecast_input,
        np.full(24, 20.0),
    )

    assert output.columns.tolist() == list(
        FORECAST_OUTPUT_COLUMNS
    )
    assert output.shape == (24, 9)


def test_output_identity_preserved(forecast_input):
    output = build_forecast_output(
        forecast_input,
        np.full(24, 20.0),
    )

    for column in [
        "timestamp",
        "building_id",
        "site_id",
        "primaryspaceusage",
    ]:
        pd.testing.assert_series_equal(
            output[column],
            forecast_input[column],
        )


def test_actual_and_predicted_values(forecast_input):
    predictions = np.full(24, 20.0)

    output = build_forecast_output(
        forecast_input,
        predictions,
    )

    np.testing.assert_array_equal(
        output["actual_kwh"],
        forecast_input["electricity_kwh"],
    )

    np.testing.assert_array_equal(
        output["predicted_kwh"],
        predictions,
    )


def test_residual_arithmetic(forecast_input):
    predictions = np.full(24, 20.0)

    output = build_forecast_output(
        forecast_input,
        predictions,
    )

    expected = (
        forecast_input["electricity_kwh"].to_numpy()
        - predictions
    )

    np.testing.assert_array_equal(
        output["residual_kwh"],
        expected,
    )

    np.testing.assert_array_equal(
        output["absolute_residual_kwh"],
        np.abs(expected),
    )


@pytest.mark.parametrize(
    "fixture_name, valid_count",
    [
        ("clean_historical_data", 24),
        ("mixed_quality_data", 18),
        ("missing_actual_data", 0),
        ("incomplete_hourly_data", 22),
        ("zero_consumption_data", 24),
    ],
)
def test_actual_availability_and_masking(
    request,
    valid_request,
    fixture_name,
    valid_count,
):
    data, _ = assess_data_quality(
        request.getfixturevalue(fixture_name),
        valid_request,
    )

    output = build_forecast_output(
        data,
        np.full(len(data), 20.0),
    )

    assert len(output) == len(data)
    assert output["actual_available"].sum() == valid_count

    unavailable = ~output["actual_available"]

    for column in [
        "actual_kwh",
        "residual_kwh",
        "absolute_residual_kwh",
    ]:
        assert output.loc[unavailable, column].isna().all()
        assert output.loc[~unavailable, column].notna().all()

    assert output["predicted_kwh"].notna().all()


@pytest.mark.parametrize(
    "value",
    [None, [], {}, "data", 123],
)
def test_invalid_input_type(value):
    with pytest.raises(
        TypeError,
        match="Input must be a pandas DataFrame",
    ):
        build_forecast_output(value, [])


def test_empty_input(forecast_input):
    with pytest.raises(
        ValueError,
        match="Forecast input is empty",
    ):
        build_forecast_output(
            forecast_input.iloc[:0],
            [],
        )


def test_duplicate_columns(forecast_input):
    data = pd.concat(
        [
            forecast_input,
            forecast_input[["electricity_kwh"]],
        ],
        axis=1,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate input columns detected",
    ):
        build_forecast_output(data, np.ones(24))


@pytest.mark.parametrize(
    "column",
    [
        "timestamp",
        "building_id",
        "site_id",
        "primaryspaceusage",
        "electricity_kwh",
        "actual_available",
    ],
)
def test_missing_metadata(forecast_input, column):
    data = forecast_input.drop(columns=[column])

    with pytest.raises(
        ValueError,
        match="Missing forecast metadata",
    ):
        build_forecast_output(data, np.ones(24))


@pytest.mark.parametrize(
    "dtype",
    ["int64", "float64", "object", "string"],
)
def test_invalid_availability_dtype(
    forecast_input,
    dtype,
):
    forecast_input["actual_available"] = (
        forecast_input["actual_available"].astype(dtype)
    )

    with pytest.raises(
        TypeError,
        match="Actual availability must be boolean",
    ):
        build_forecast_output(
            forecast_input,
            np.ones(24),
        )


def test_missing_availability_flag(forecast_input):
    forecast_input["actual_available"] = (
        forecast_input["actual_available"].astype("boolean")
    )

    forecast_input.loc[0, "actual_available"] = pd.NA

    with pytest.raises(
        ValueError,
        match="Missing actual availability flags",
    ):
        build_forecast_output(
            forecast_input,
            np.ones(24),
        )


@pytest.mark.parametrize(
    "failure, error_type, message",
    [
        ("dtype", TypeError, "Invalid timestamp type"),
        ("missing", ValueError, "Missing timestamps detected"),
        ("duplicate", ValueError, "Duplicate forecast records"),
        ("unsorted", ValueError, "Forecast records must be chronological"),
    ],
)
def test_invalid_timestamps(
    forecast_input,
    failure,
    error_type,
    message,
):
    data = forecast_input.copy()

    if failure == "dtype":
        data["timestamp"] = data["timestamp"].astype(str)
    elif failure == "missing":
        data.loc[0, "timestamp"] = pd.NaT
    elif failure == "duplicate":
        data.loc[1, "timestamp"] = data.loc[0, "timestamp"]
    elif failure == "unsorted":
        data = data.iloc[::-1]

    with pytest.raises(error_type, match=message):
        build_forecast_output(data, np.ones(24))


@pytest.mark.parametrize(
    "predictions",
    [
        np.ones(23),
        np.ones(25),
        np.ones((24, 1)),
        np.ones((1, 24)),
        np.array([]),
        1.0,
    ],
)
def test_prediction_shape(forecast_input, predictions):
    with pytest.raises(
        ValueError,
        match="Forecast record count mismatch",
    ):
        build_forecast_output(
            forecast_input,
            predictions,
        )


@pytest.mark.parametrize(
    "value, message",
    [
        (np.nan, "Non-finite predictions detected"),
        (np.inf, "Non-finite predictions detected"),
        (-np.inf, "Non-finite predictions detected"),
        (-1.0, "Negative predictions detected"),
    ],
)
def test_invalid_prediction_values(
    forecast_input,
    value,
    message,
):
    predictions = np.ones(24)
    predictions[0] = value

    with pytest.raises(ValueError, match=message):
        build_forecast_output(
            forecast_input,
            predictions,
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf, -1.0],
)
def test_invalid_actual_marked_available(
    forecast_input,
    value,
):
    forecast_input.loc[0, "electricity_kwh"] = value

    with pytest.raises(
        ValueError,
        match="Invalid consumption marked as available",
    ):
        build_forecast_output(
            forecast_input,
            np.ones(24),
        )


def test_non_numeric_actual(forecast_input):
    forecast_input["electricity_kwh"] = (
        forecast_input["electricity_kwh"].astype(object)
    )

    forecast_input.loc[0, "electricity_kwh"] = "invalid"

    with pytest.raises(ValueError):
        build_forecast_output(
            forecast_input,
            np.ones(24),
        )


def test_zero_actual_and_prediction(forecast_input):
    forecast_input["electricity_kwh"] = 0.0

    output = build_forecast_output(
        forecast_input,
        np.zeros(24),
    )

    assert (output["actual_kwh"] == 0).all()
    assert (output["predicted_kwh"] == 0).all()
    assert (output["residual_kwh"] == 0).all()
    assert output["actual_available"].all()


def test_single_record_output(forecast_input):
    output = build_forecast_output(
        forecast_input.iloc[[0]],
        [20.0],
    )

    assert output.shape == (1, 9)


def test_non_default_index_preserved(forecast_input):
    forecast_input.index = pd.Index(
        range(100, 124),
        name="record_id",
    )

    output = build_forecast_output(
        forecast_input,
        np.ones(24),
    )

    assert output.index.equals(forecast_input.index)


def test_output_data_types(forecast_input):
    output = build_forecast_output(
        forecast_input,
        np.ones(24),
    )

    for column in [
        "actual_kwh",
        "predicted_kwh",
        "residual_kwh",
        "absolute_residual_kwh",
    ]:
        assert output[column].dtype == np.float64

    assert output["actual_available"].dtype == bool


def test_input_not_mutated(forecast_input):
    original = forecast_input.copy(deep=True)
    predictions = np.ones(24)
    original_predictions = predictions.copy()

    build_forecast_output(
        forecast_input,
        predictions,
    )

    pd.testing.assert_frame_equal(
        forecast_input,
        original,
    )

    np.testing.assert_array_equal(
        predictions,
        original_predictions,
    )


def test_output_independent_of_input(forecast_input):
    original = forecast_input.copy(deep=True)

    output = build_forecast_output(
        forecast_input,
        np.ones(24),
    )

    output.loc[0, "building_id"] = "Modified"

    pd.testing.assert_frame_equal(
        forecast_input,
        original,
    )


def test_output_deterministic(forecast_input):
    first = build_forecast_output(
        forecast_input,
        np.ones(24),
    )

    second = build_forecast_output(
        forecast_input,
        np.ones(24),
    )

    pd.testing.assert_frame_equal(first, second)
