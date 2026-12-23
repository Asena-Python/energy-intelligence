"""Tests for strict JSON serialization."""

from copy import deepcopy
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import json
import numpy as np
import pandas as pd
import pytest

from pipeline.result_validation import (
    EXPECTED_RESULT_FIELDS,
    METADATA_FIELDS,
    DATAFRAME_FIELDS,
)
from pipeline.serialization import (
    SERIALIZATION_VERSION,
    to_json_value,
    serialize_dataframe,
    serialize_pipeline_result,
    pipeline_result_to_json,
)

from tests.unit.test_result_validation import synthetic_pipeline_result


pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, None),
        (pd.NA, None),
        (pd.NaT, None),
        (np.nan, None),
        (np.float32(np.nan), None),
        (np.float64(np.nan), None),
        (np.datetime64("NaT"), None),
        (True, True),
        (False, False),
        (np.bool_(True), True),
        (np.bool_(False), False),
        (0, 0),
        (-10, -10),
        (np.int8(5), 5),
        (np.int32(10), 10),
        (np.int64(20), 20),
        (np.uint64(30), 30),
        (1.5, 1.5),
        (np.float32(1.5), 1.5),
        (np.float64(2.5), 2.5),
        (0.0, 0.0),
        (-1.5, -1.5),
        ("", ""),
        ("Energy Intelligence", "Energy Intelligence"),
        ("Enerji ölçümü", "Enerji ölçümü"),
        (date(2017, 10, 1), "2017-10-01"),
        (datetime(2017, 10, 1, 12), "2017-10-01T12:00:00"),
        (pd.Timestamp("2017-10-01 12:00:00"), "2017-10-01T12:00:00"),
        (np.datetime64("2017-10-01T12:00:00"), "2017-10-01T12:00:00"),
        (pd.Timestamp("2017-10-01T12:00:00Z"), "2017-10-01T12:00:00+00:00"),
        ([], []),
        ((), []),
        ({}, {}),
        ((1, 2), [1, 2]),
        ([np.int64(1), pd.NA], [1, None]),
        ({"value": np.float64(2.5)}, {"value": 2.5}),
    ],
)
def test_json_scalar_conversion(value, expected):
    result = to_json_value(value)

    assert result == expected
    assert type(result) is type(expected)
    assert json.loads(json.dumps(result, allow_nan=False)) == expected


@pytest.mark.parametrize(
    "value",
    [np.inf, -np.inf, np.float32(np.inf), np.float64(-np.inf)],
)
def test_infinite_values(value):
    with pytest.raises(ValueError, match="Infinite values cannot be serialized"):
        to_json_value(value)


@pytest.mark.parametrize(
    "value",
    [
        {1: "value"},
        {None: "value"},
        {(1, 2): "value"},
        {"nested": {1: "value"}},
    ],
)
def test_nonstring_json_keys(value):
    with pytest.raises(TypeError, match="JSON object keys must be strings"):
        to_json_value(value)


@pytest.mark.parametrize(
    "value",
    [
        complex(1, 2),
        {1, 2},
        b"energy",
        np.array([1, 2]),
        Decimal("1.5"),
        Path("energy"),
        pd.Series([1, 2]),
        pd.DataFrame({"x": [1]}),
        object(),
    ],
)
def test_unsupported_serialization_types(value):
    with pytest.raises(TypeError, match="Unsupported serialization type"):
        to_json_value(value)


def test_nested_json_conversion():
    source = {
        "records": (
            {"value": np.int64(5), "missing": pd.NA},
            {"timestamp": pd.Timestamp("2017-10-01")},
        ),
        "quality": [True, np.nan, np.float32(1.5)],
    }

    expected = {
        "records": [
            {"value": 5, "missing": None},
            {"timestamp": "2017-10-01T00:00:00"},
        ],
        "quality": [True, None, 1.5],
    }

    assert to_json_value(source) == expected


def test_nested_infinite_value():
    with pytest.raises(ValueError):
        to_json_value({"records": [{"value": np.inf}]})


@pytest.mark.parametrize("value", [None, [], {}, 123, "frame"])
def test_invalid_dataframe(value):
    with pytest.raises(TypeError, match="Serialization input must be a DataFrame"):
        serialize_dataframe(value)


def test_duplicate_columns():
    frame = pd.DataFrame([[1, 2]], columns=["x", "x"])

    with pytest.raises(ValueError, match="Duplicate DataFrame columns"):
        serialize_dataframe(frame)


@pytest.mark.parametrize("column", [1, None, ("a", "b")])
def test_nonstring_dataframe_columns(column):
    frame = pd.DataFrame([[1]], columns=[column])

    with pytest.raises(TypeError, match="DataFrame column names must be strings"):
        serialize_dataframe(frame)


def test_dataframe_schema_and_records():
    frame = pd.DataFrame({
        "building_id": ["Building_A", "Building_B"],
        "timestamp": pd.date_range("2017-10-01", periods=2, freq="h"),
        "actual_kwh": [12.5, np.nan],
        "predicted_kwh": [10.0, 11.0],
        "actual_available": [True, False],
    }, index=[100, 200])

    payload = serialize_dataframe(frame)

    assert payload["columns"] == frame.columns.tolist()
    assert payload["record_count"] == 2

    assert payload["records"] == [
        {
            "building_id": "Building_A",
            "timestamp": "2017-10-01T00:00:00",
            "actual_kwh": 12.5,
            "predicted_kwh": 10.0,
            "actual_available": True,
        },
        {
            "building_id": "Building_B",
            "timestamp": "2017-10-01T01:00:00",
            "actual_kwh": None,
            "predicted_kwh": 11.0,
            "actual_available": False,
        },
    ]

    assert json.loads(json.dumps(payload, allow_nan=False)) == payload


def test_nullable_dataframe_types():
    frame = pd.DataFrame({
        "integer": pd.Series([1, pd.NA], dtype="Int64"),
        "boolean": pd.Series([True, pd.NA], dtype="boolean"),
        "string": pd.Series(["Energy", pd.NA], dtype="string"),
        "timestamp": [pd.Timestamp("2017-10-01"), pd.NaT],
    })

    payload = serialize_dataframe(frame)

    assert payload["records"][1] == {
        "integer": None,
        "boolean": None,
        "string": None,
        "timestamp": None,
    }


def test_empty_dataframe_with_schema():
    frame = pd.DataFrame({
        "event_id": pd.Series(dtype="string"),
        "event_start": pd.Series(dtype="datetime64[ns]"),
    })

    assert serialize_dataframe(frame) == {
        "columns": ["event_id", "event_start"],
        "record_count": 0,
        "records": [],
    }


def test_empty_dataframe_without_schema():
    assert serialize_dataframe(pd.DataFrame()) == {
        "columns": [],
        "record_count": 0,
        "records": [],
    }


@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_infinite_dataframe_values(value):
    frame = pd.DataFrame({"energy": [value]})

    with pytest.raises(ValueError):
        serialize_dataframe(frame)


def test_dataframe_record_count_guard():
    frame = pd.DataFrame({"energy": [1.0, 2.0]})

    with patch.object(
        pd.DataFrame,
        "itertuples",
        return_value=iter([(1.0,)]),
    ):
        with pytest.raises(RuntimeError, match="Serialized record count mismatch"):
            serialize_dataframe(frame)


def test_dataframe_nonmutation():
    frame = pd.DataFrame({
        "energy": [1.0, np.nan],
        "timestamp": [pd.Timestamp("2017-10-01"), pd.NaT],
    })

    original = frame.copy(deep=True)

    first = serialize_dataframe(frame)
    second = serialize_dataframe(frame)

    assert first == second
    pd.testing.assert_frame_equal(frame, original)


def test_complete_result_serialization(
    synthetic_pipeline_result, valid_request
):
    result = synthetic_pipeline_result
    payload = serialize_pipeline_result(result, valid_request)

    assert tuple(payload) == EXPECTED_RESULT_FIELDS
    assert len(payload) == 9

    for field in DATAFRAME_FIELDS:
        frame = getattr(result, field)
        serialized = payload[field]

        assert serialized["record_count"] == len(frame)
        assert serialized["columns"] == frame.columns.tolist()
        assert len(serialized["records"]) == len(frame)

    for field in METADATA_FIELDS:
        if field != "execution_summary":
            assert payload[field] == getattr(result, field)

    metadata = payload["execution_summary"]["serialization"]

    assert metadata == {
        "serialization_version": SERIALIZATION_VERSION,
        "serialization_format": "JSON",
        "dataframe_format": "Records With Schema",
        "timestamp_format": "ISO 8601",
        "timestamp_convention": "local",
        "missing_value_representation": "null",
        "dataframe_index_included": False,
        "result_contract_fields": 9,
        "dataframe_fields": 3,
        "metadata_fields": 6,
        "result_validation_passed": True,
        "result_validation_checks": 46,
        "hourly_records_preserved": True,
        "event_records_preserved": True,
    }

    assert json.loads(
        json.dumps(payload, allow_nan=False)
    ) == payload


@pytest.mark.parametrize("indent", [None, 0, 2, 4])
def test_json_string_roundtrip(
    synthetic_pipeline_result, valid_request, indent
):
    text = pipeline_result_to_json(
        synthetic_pipeline_result,
        valid_request,
        indent=indent,
    )

    assert isinstance(text, str)

    assert json.loads(text) == serialize_pipeline_result(
        synthetic_pipeline_result, valid_request
    )


def test_unicode_json_output(
    synthetic_pipeline_result, valid_request
):
    synthetic_pipeline_result.request_metadata["description"] = "Enerji ölçümü"

    text = pipeline_result_to_json(
        synthetic_pipeline_result, valid_request
    )

    assert "Enerji ölçümü" in text


def test_invalid_result_rejected_before_serialization(
    synthetic_pipeline_result, valid_request
):
    synthetic_pipeline_result.model_metadata["input_features"] = 46

    with patch(
        "pipeline.serialization.serialize_dataframe"
    ) as serializer:

        with pytest.raises(RuntimeError, match="model_feature_count_correct"):
            serialize_pipeline_result(
                synthetic_pipeline_result, valid_request
            )

        serializer.assert_not_called()


def test_unknown_serialization_field(
    synthetic_pipeline_result, valid_request
):
    with patch(
        "pipeline.serialization.DATAFRAME_FIELDS", ()
    ):
        with pytest.raises(RuntimeError, match="Unknown result field"):
            serialize_pipeline_result(
                synthetic_pipeline_result, valid_request
            )


@pytest.mark.parametrize("field", DATAFRAME_FIELDS)
def test_serialized_result_count_mismatch(
    synthetic_pipeline_result, valid_request, field
):
    target = getattr(synthetic_pipeline_result, field)

    def corrupted_serializer(frame):
        payload = serialize_dataframe(frame)

        if frame is target:
            payload["record_count"] += 1

        return payload

    with patch(
        "pipeline.serialization.serialize_dataframe",
        side_effect=corrupted_serializer,
    ):
        with pytest.raises(RuntimeError, match="Serialized record mismatch"):
            serialize_pipeline_result(
                synthetic_pipeline_result, valid_request
            )


def test_result_serialization_nonmutation(
    synthetic_pipeline_result, valid_request
):
    result = synthetic_pipeline_result
    original = deepcopy(result)

    first = serialize_pipeline_result(result, valid_request)
    second = serialize_pipeline_result(result, valid_request)

    assert first == second

    for field in METADATA_FIELDS:
        assert getattr(result, field) == getattr(original, field)

    for field in DATAFRAME_FIELDS:
        pd.testing.assert_frame_equal(
            getattr(result, field), getattr(original, field)
        )

    assert "serialization" not in result.execution_summary


def test_serialized_payload_independence(
    synthetic_pipeline_result, valid_request
):
    result = synthetic_pipeline_result

    payload = serialize_pipeline_result(result, valid_request)

    payload["request_metadata"]["building_id"] = "Changed"
    payload["forecast_results"]["records"][0]["predicted_kwh"] = 999
    payload["execution_summary"]["integrity"]["records_preserved"] = False

    assert result.request_metadata["building_id"] == valid_request.building_id
    assert result.forecast_results.iloc[0]["predicted_kwh"] != 999
    assert result.execution_summary["integrity"]["records_preserved"] is True
