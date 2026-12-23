"""Unit tests for data quality accounting and edge cases."""

from dataclasses import replace
from datetime import timedelta
import json

import numpy as np
import pandas as pd
import pytest

from pipeline.config import REQUIRED_METADATA_COLUMNS
from pipeline.data_quality import assess_data_quality


pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "fixture_name, loaded, valid, excluded, missing",
    [
        ("clean_historical_data", 24, 24, 0, 0),
        ("mixed_quality_data", 24, 18, 6, 0),
        ("missing_actual_data", 24, 0, 24, 0),
        ("incomplete_hourly_data", 22, 22, 0, 2),
        ("zero_consumption_data", 24, 24, 0, 0),
    ],
)
def test_record_accounting(
    request,
    valid_request,
    fixture_name,
    loaded,
    valid,
    excluded,
    missing,
):

    data = request.getfixturevalue(fixture_name)

    result, summary = assess_data_quality(
        data,
        valid_request,
    )

    assert len(result) == loaded
    assert summary["expected_hourly_records"] == 24
    assert summary["loaded_records"] == loaded
    assert summary["valid_actual_records"] == valid
    assert summary["excluded_actual_records"] == excluded
    assert summary["missing_hourly_records"] == missing

    assert loaded + missing == 24
    assert valid + excluded == loaded


@pytest.mark.parametrize(
    "fixture_name, coverage, valid_coverage, eligibility",
    [
        ("clean_historical_data", 100, 100, 100),
        ("mixed_quality_data", 100, 75, 75),
        ("missing_actual_data", 100, 0, 0),
        (
            "incomplete_hourly_data",
            22 / 24 * 100,
            22 / 24 * 100,
            100,
        ),
        ("zero_consumption_data", 100, 100, 100),
    ],
)
def test_coverage_percentages(
    request,
    valid_request,
    fixture_name,
    coverage,
    valid_coverage,
    eligibility,
):

    data = request.getfixturevalue(fixture_name)

    _, summary = assess_data_quality(
        data,
        valid_request,
    )

    assert summary["record_coverage_pct"] == (
        pytest.approx(coverage)
    )

    assert summary["valid_actual_coverage_pct"] == (
        pytest.approx(valid_coverage)
    )

    assert summary["actual_eligibility_pct"] == (
        pytest.approx(eligibility)
    )


def test_individual_quality_issue_counts(
    valid_request,
    mixed_quality_data,
):

    _, summary = assess_data_quality(
        mixed_quality_data,
        valid_request,
    )

    expected = {
        "missing_consumption_records": 1,
        "infinite_consumption_records": 1,
        "negative_consumption_records": 1,
        "imputed_consumption_records": 1,
        "missing_timestamp_flag_records": 1,
        "unknown_quality_flag_records": 1,
        "valid_zero_consumption_records": 1,
    }

    for key, value in expected.items():

        assert summary[key] == value


def test_overlapping_quality_issue_counts(
    valid_request,
    clean_historical_data,
):

    data = clean_historical_data.copy(deep=True)

    data.loc[0, "electricity_kwh"] = np.nan
    data.loc[0, "electricity_imputed_flag"] = True
    data.loc[0, "missing_timestamp_flag"] = True

    result, summary = assess_data_quality(
        data,
        valid_request,
    )

    assert summary["missing_consumption_records"] == 1
    assert summary["imputed_consumption_records"] == 1
    assert summary["missing_timestamp_flag_records"] == 1

    assert summary["excluded_actual_records"] == 1
    assert summary["valid_actual_records"] == 23

    assert summary["quality_issue_counts_may_overlap"] is True

    assert result.loc[0, "actual_quality_status"] == (
        "Missing Timestamp"
    )


def test_negative_infinity_not_double_counted(
    valid_request,
    clean_historical_data,
):

    data = clean_historical_data.copy()

    data.loc[0, "electricity_kwh"] = -np.inf

    _, summary = assess_data_quality(
        data,
        valid_request,
    )

    assert summary["infinite_consumption_records"] == 1
    assert summary["negative_consumption_records"] == 0
    assert summary["excluded_actual_records"] == 1


def test_invalid_zero_not_counted_as_valid(
    valid_request,
    zero_consumption_data,
):

    data = zero_consumption_data.copy()

    data.loc[0, "electricity_imputed_flag"] = True
    data.loc[1, "missing_timestamp_flag"] = True
    data.loc[2, "electricity_imputed_flag"] = pd.NA

    _, summary = assess_data_quality(
        data,
        valid_request,
    )

    assert summary["valid_zero_consumption_records"] == 21
    assert summary["valid_actual_records"] == 21
    assert summary["excluded_actual_records"] == 3


def test_unknown_flags_count_records_not_flags(
    valid_request,
    clean_historical_data,
):

    data = clean_historical_data.copy()

    data.loc[0, "electricity_imputed_flag"] = pd.NA
    data.loc[0, "missing_timestamp_flag"] = pd.NA

    _, summary = assess_data_quality(
        data,
        valid_request,
    )

    assert summary["unknown_quality_flag_records"] == 1
    assert summary["excluded_actual_records"] == 1


@pytest.mark.parametrize(
    "fixture_name",
    [
        "clean_historical_data",
        "mixed_quality_data",
        "missing_actual_data",
        "incomplete_hourly_data",
        "zero_consumption_data",
    ],
)
def test_summary_consistency(
    request,
    valid_request,
    fixture_name,
):

    data = request.getfixturevalue(fixture_name)

    _, summary = assess_data_quality(
        data,
        valid_request,
    )

    distribution = summary["quality_status_distribution"]

    assert sum(distribution.values()) == (
        summary["loaded_records"]
    )

    assert distribution.get("Valid", 0) == (
        summary["valid_actual_records"]
    )

    assert sum(
        count
        for status, count in distribution.items()
        if status != "Valid"
    ) == summary["excluded_actual_records"]

    for key in [
        "record_coverage_pct",
        "valid_actual_coverage_pct",
        "actual_eligibility_pct",
    ]:

        assert 0 <= summary[key] <= 100

    assert summary["valid_actual_coverage_pct"] <= (
        summary["record_coverage_pct"]
    )


@pytest.mark.parametrize(
    "value",
    [None, [], {}, "data", 123],
)
def test_invalid_input_type(
    valid_request,
    value,
):

    with pytest.raises(
        TypeError,
        match="Input must be a pandas DataFrame",
    ):

        assess_data_quality(value, valid_request)


def test_empty_dataframe(
    valid_request,
    clean_historical_data,
):

    with pytest.raises(
        ValueError,
        match="Historical input data is empty",
    ):

        assess_data_quality(
            clean_historical_data.iloc[:0],
            valid_request,
        )


def test_duplicate_columns(
    valid_request,
    clean_historical_data,
):

    data = pd.concat(
        [
            clean_historical_data,
            clean_historical_data[["electricity_kwh"]],
        ],
        axis=1,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate columns detected",
    ):

        assess_data_quality(data, valid_request)


@pytest.mark.parametrize(
    "column",
    REQUIRED_METADATA_COLUMNS,
)
def test_missing_metadata_columns(
    valid_request,
    clean_historical_data,
    column,
):

    data = clean_historical_data.drop(columns=[column])

    with pytest.raises(
        ValueError,
        match="Missing metadata columns",
    ):

        assess_data_quality(data, valid_request)


@pytest.mark.parametrize(
    "failure, error_type, message",
    [
        (
            "invalid_dtype",
            TypeError,
            "Invalid timestamp data type",
        ),
        (
            "missing",
            ValueError,
            "Missing timestamps detected",
        ),
        (
            "timezone",
            ValueError,
            "Expected timezone-naive timestamps",
        ),
        (
            "duplicate",
            ValueError,
            "Duplicate hourly timestamps detected",
        ),
        (
            "non_hourly",
            ValueError,
            "Non-hourly timestamps detected",
        ),
        (
            "before_start",
            ValueError,
            "Records outside requested dates",
        ),
        (
            "after_end",
            ValueError,
            "Records outside requested dates",
        ),
    ],
)
def test_invalid_timestamps(
    valid_request,
    clean_historical_data,
    failure,
    error_type,
    message,
):

    data = clean_historical_data.copy(deep=True)

    if failure == "invalid_dtype":

        data["timestamp"] = data["timestamp"].astype(str)

    elif failure == "missing":

        data.loc[0, "timestamp"] = pd.NaT

    elif failure == "timezone":

        data["timestamp"] = (
            data["timestamp"].dt.tz_localize("UTC")
        )

    elif failure == "duplicate":

        data.loc[1, "timestamp"] = data.loc[0, "timestamp"]

    elif failure == "non_hourly":

        data.loc[0, "timestamp"] += pd.Timedelta(minutes=15)

    elif failure == "before_start":

        data.loc[0, "timestamp"] -= pd.Timedelta(hours=1)

    elif failure == "after_end":

        data.loc[23, "timestamp"] += pd.Timedelta(hours=1)

    with pytest.raises(error_type, match=message):

        assess_data_quality(data, valid_request)


@pytest.mark.parametrize(
    "column",
    ["site_id", "building_id"],
)
@pytest.mark.parametrize(
    "value",
    ["Unknown_Identifier", None, pd.NA],
)
def test_invalid_record_identity(
    valid_request,
    clean_historical_data,
    column,
    value,
):

    data = clean_historical_data.copy()

    data.loc[0, column] = value

    with pytest.raises(
        ValueError,
        match=f"Unexpected {column} detected",
    ):

        assess_data_quality(data, valid_request)


@pytest.mark.parametrize(
    "column",
    [
        "electricity_imputed_flag",
        "missing_timestamp_flag",
    ],
)
@pytest.mark.parametrize(
    "dtype",
    ["int64", "float64", "object", "string"],
)
def test_invalid_quality_flag_dtype(
    valid_request,
    clean_historical_data,
    column,
    dtype,
):

    data = clean_historical_data.copy()

    data[column] = data[column].astype(dtype)

    with pytest.raises(
        TypeError,
        match=f"Expected boolean quality flag: {column}",
    ):

        assess_data_quality(data, valid_request)


@pytest.mark.parametrize(
    "value",
    ["invalid", "unknown", "12 kWh"],
)
def test_non_numeric_consumption(
    valid_request,
    clean_historical_data,
    value,
):

    data = clean_historical_data.copy()

    data["electricity_kwh"] = (
        data["electricity_kwh"].astype(object)
    )

    data.loc[0, "electricity_kwh"] = value

    with pytest.raises(ValueError):

        assess_data_quality(data, valid_request)


def test_single_valid_record(
    valid_request,
    clean_historical_data,
):

    data = clean_historical_data.iloc[[0]].copy()

    result, summary = assess_data_quality(
        data,
        valid_request,
    )

    assert len(result) == 1
    assert summary["valid_actual_records"] == 1
    assert summary["missing_hourly_records"] == 23

    assert summary["record_coverage_pct"] == (
        pytest.approx(100 / 24)
    )

    assert summary["actual_eligibility_pct"] == 100


def test_single_invalid_record(
    valid_request,
    clean_historical_data,
):

    data = clean_historical_data.iloc[[0]].copy()

    data.loc[0, "electricity_kwh"] = np.nan

    _, summary = assess_data_quality(
        data,
        valid_request,
    )

    assert summary["loaded_records"] == 1
    assert summary["excluded_actual_records"] == 1
    assert summary["missing_hourly_records"] == 23
    assert summary["actual_eligibility_pct"] == 0


def test_multi_day_accounting(
    valid_request,
    clean_historical_data,
):

    request = replace(
        valid_request,
        end_date=valid_request.end_date + timedelta(days=1),
    )

    second_day = clean_historical_data.copy()

    second_day["timestamp"] += pd.Timedelta(days=1)

    data = pd.concat(
        [clean_historical_data, second_day],
        ignore_index=True,
    )

    _, summary = assess_data_quality(data, request)

    assert summary["expected_hourly_records"] == 48
    assert summary["loaded_records"] == 48
    assert summary["valid_actual_records"] == 48
    assert summary["missing_hourly_records"] == 0
    assert summary["record_coverage_pct"] == 100


def test_non_default_index_preserved(
    valid_request,
    mixed_quality_data,
):

    data = mixed_quality_data.copy()

    data.index = pd.Index(
        range(100, 124),
        name="record_id",
    )

    result, summary = assess_data_quality(
        data,
        valid_request,
    )

    assert result.index.equals(data.index)
    assert summary["valid_actual_records"] == 18
    assert summary["excluded_actual_records"] == 6


def test_unsorted_records_preserved(
    valid_request,
    clean_historical_data,
):

    data = clean_historical_data.sample(
        frac=1,
        random_state=42,
    )

    result, summary = assess_data_quality(
        data,
        valid_request,
    )

    pd.testing.assert_series_equal(
        result["timestamp"],
        data["timestamp"],
    )

    assert result.index.equals(data.index)
    assert summary["valid_actual_records"] == 24


def test_invalid_request_rejected(
    clean_historical_data,
):

    with pytest.raises(
        TypeError,
        match="Request must be a PipelineRequest instance",
    ):

        assess_data_quality(
            clean_historical_data,
            None,
        )


@pytest.mark.parametrize(
    "fixture_name",
    [
        "clean_historical_data",
        "mixed_quality_data",
        "missing_actual_data",
        "incomplete_hourly_data",
        "zero_consumption_data",
    ],
)
def test_summary_strict_json_compatibility(
    request,
    valid_request,
    fixture_name,
):

    data = request.getfixturevalue(fixture_name)

    _, summary = assess_data_quality(
        data,
        valid_request,
    )

    encoded = json.dumps(
        summary,
        allow_nan=False,
    )

    assert json.loads(encoded) == summary
