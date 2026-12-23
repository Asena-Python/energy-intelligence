"""Unit tests for historical data quality classification."""

import numpy as np
import pandas as pd
import pytest

from pipeline.data_quality import assess_data_quality


pytestmark = pytest.mark.unit


def test_clean_data_classification(
    valid_request,
    clean_historical_data,
):

    result, summary = assess_data_quality(
        clean_historical_data,
        valid_request,
    )

    assert len(result) == 24
    assert result["actual_available"].all()
    assert result["actual_quality_status"].eq("Valid").all()
    assert summary["valid_actual_records"] == 24
    assert summary["excluded_actual_records"] == 0


@pytest.mark.parametrize(
    "target, expected_status, expected_available",
    [
        (10.0, "Valid", True),
        (0.0, "Valid", True),
        (-0.0, "Valid", True),
        (0.000001, "Valid", True),
        (1000000.0, "Valid", True),
        (np.nan, "Missing Consumption", False),
        (np.inf, "Infinite Consumption", False),
        (-np.inf, "Infinite Consumption", False),
        (-1.0, "Negative Consumption", False),
        (-0.000001, "Negative Consumption", False),
    ],
)
def test_consumption_classification(
    valid_request,
    clean_historical_data,
    target,
    expected_status,
    expected_available,
):

    data = clean_historical_data.copy(deep=True)

    data.loc[0, "electricity_kwh"] = target

    result, summary = assess_data_quality(
        data,
        valid_request,
    )

    assert result.loc[0, "actual_quality_status"] == (
        expected_status
    )

    assert bool(
        result.loc[0, "actual_available"]
    ) is expected_available

    assert summary["valid_actual_records"] == (
        24 if expected_available else 23
    )


@pytest.mark.parametrize(
    "imputed, missing_timestamp, expected_status, available",
    [
        (False, False, "Valid", True),
        (True, False, "Imputed Consumption", False),
        (False, True, "Missing Timestamp", False),
        (True, True, "Missing Timestamp", False),
        (pd.NA, False, "Unknown Quality Flag", False),
        (False, pd.NA, "Unknown Quality Flag", False),
        (pd.NA, True, "Unknown Quality Flag", False),
        (True, pd.NA, "Unknown Quality Flag", False),
        (pd.NA, pd.NA, "Unknown Quality Flag", False),
    ],
)
def test_quality_flag_classification(
    valid_request,
    clean_historical_data,
    imputed,
    missing_timestamp,
    expected_status,
    available,
):

    data = clean_historical_data.copy(deep=True)

    data.loc[0, "electricity_imputed_flag"] = imputed

    data.loc[0, "missing_timestamp_flag"] = (
        missing_timestamp
    )

    result, _ = assess_data_quality(
        data,
        valid_request,
    )

    assert result.loc[0, "actual_quality_status"] == (
        expected_status
    )

    assert bool(
        result.loc[0, "actual_available"]
    ) is available


@pytest.mark.parametrize(
    "target, imputed, missing_timestamp, expected_status",
    [
        (
            np.nan, True, True,
            "Missing Timestamp",
        ),
        (
            np.inf, True, True,
            "Missing Timestamp",
        ),
        (
            -5.0, True, True,
            "Missing Timestamp",
        ),
        (
            np.nan, True, False,
            "Missing Consumption",
        ),
        (
            np.inf, True, False,
            "Infinite Consumption",
        ),
        (
            -np.inf, True, False,
            "Infinite Consumption",
        ),
        (
            -5.0, True, False,
            "Negative Consumption",
        ),
        (
            np.nan, pd.NA, True,
            "Unknown Quality Flag",
        ),
        (
            np.inf, True, pd.NA,
            "Unknown Quality Flag",
        ),
        (
            -5.0, pd.NA, False,
            "Unknown Quality Flag",
        ),
        (
            0.0, True, False,
            "Imputed Consumption",
        ),
        (
            0.0, False, True,
            "Missing Timestamp",
        ),
        (
            0.0, pd.NA, False,
            "Unknown Quality Flag",
        ),
    ],
)
def test_quality_classification_priority(
    valid_request,
    clean_historical_data,
    target,
    imputed,
    missing_timestamp,
    expected_status,
):

    data = clean_historical_data.copy(deep=True)

    data.loc[0, "electricity_kwh"] = target

    data.loc[0, "electricity_imputed_flag"] = imputed

    data.loc[0, "missing_timestamp_flag"] = (
        missing_timestamp
    )

    result, summary = assess_data_quality(
        data,
        valid_request,
    )

    assert result.loc[0, "actual_quality_status"] == (
        expected_status
    )

    assert not bool(
        result.loc[0, "actual_available"]
    )

    assert summary["excluded_actual_records"] == 1


def test_mixed_quality_classification(
    valid_request,
    mixed_quality_data,
):

    result, summary = assess_data_quality(
        mixed_quality_data,
        valid_request,
    )

    expected_statuses = [
        "Missing Consumption",
        "Infinite Consumption",
        "Negative Consumption",
        "Imputed Consumption",
        "Missing Timestamp",
        "Unknown Quality Flag",
        "Valid",
    ]

    assert result.iloc[:7][
        "actual_quality_status"
    ].tolist() == expected_statuses

    assert result.iloc[:7][
        "actual_available"
    ].tolist() == [
        False,
        False,
        False,
        False,
        False,
        False,
        True,
    ]

    assert summary["valid_actual_records"] == 18
    assert summary["excluded_actual_records"] == 6


def test_mixed_quality_distribution(
    valid_request,
    mixed_quality_data,
):

    _, summary = assess_data_quality(
        mixed_quality_data,
        valid_request,
    )

    assert summary["quality_status_distribution"] == {
        "Valid": 18,
        "Missing Consumption": 1,
        "Infinite Consumption": 1,
        "Negative Consumption": 1,
        "Imputed Consumption": 1,
        "Missing Timestamp": 1,
        "Unknown Quality Flag": 1,
    }


def test_all_missing_consumption(
    valid_request,
    missing_actual_data,
):

    result, summary = assess_data_quality(
        missing_actual_data,
        valid_request,
    )

    assert len(result) == 24
    assert not result["actual_available"].any()

    assert result["actual_quality_status"].eq(
        "Missing Consumption"
    ).all()

    assert summary["missing_consumption_records"] == 24
    assert summary["valid_actual_records"] == 0
    assert summary["excluded_actual_records"] == 24


def test_all_observed_zero_consumption(
    valid_request,
    zero_consumption_data,
):

    result, summary = assess_data_quality(
        zero_consumption_data,
        valid_request,
    )

    assert result["actual_available"].all()
    assert result["actual_quality_status"].eq("Valid").all()

    assert summary["valid_zero_consumption_records"] == 24
    assert summary["valid_actual_records"] == 24


@pytest.mark.parametrize(
    "flag",
    [
        "electricity_imputed_flag",
        "missing_timestamp_flag",
    ],
)
@pytest.mark.parametrize(
    "dtype",
    ["bool", "boolean"],
)
def test_supported_boolean_flag_types(
    valid_request,
    clean_historical_data,
    flag,
    dtype,
):

    data = clean_historical_data.copy(deep=True)

    data[flag] = data[flag].astype(dtype)

    result, _ = assess_data_quality(
        data,
        valid_request,
    )

    assert result["actual_available"].all()


@pytest.mark.parametrize(
    "value",
    ["10.5", "0", "-5"],
)
def test_numeric_string_consumption(
    valid_request,
    clean_historical_data,
    value,
):

    data = clean_historical_data.copy(deep=True)

    data["electricity_kwh"] = (
        data["electricity_kwh"].astype(str)
    )

    data.loc[0, "electricity_kwh"] = value

    result, _ = assess_data_quality(
        data,
        valid_request,
    )

    expected = (
        "Negative Consumption"
        if float(value) < 0
        else "Valid"
    )

    assert result.loc[0, "actual_quality_status"] == expected


def test_actual_availability_boolean_contract(
    valid_request,
    mixed_quality_data,
):

    result, _ = assess_data_quality(
        mixed_quality_data,
        valid_request,
    )

    assert pd.api.types.is_bool_dtype(
        result["actual_available"]
    )

    assert not result["actual_available"].isna().any()


def test_status_availability_consistency(
    valid_request,
    mixed_quality_data,
):

    result, _ = assess_data_quality(
        mixed_quality_data,
        valid_request,
    )

    expected = result["actual_quality_status"].eq("Valid")

    assert (
        result["actual_available"] == expected
    ).all()


def test_no_records_dropped(
    valid_request,
    mixed_quality_data,
):

    result, _ = assess_data_quality(
        mixed_quality_data,
        valid_request,
    )

    assert len(result) == len(mixed_quality_data)
    assert result.index.equals(mixed_quality_data.index)

    pd.testing.assert_frame_equal(
        result[mixed_quality_data.columns],
        mixed_quality_data,
    )


def test_quality_assessment_does_not_mutate_input(
    valid_request,
    mixed_quality_data,
):

    original = mixed_quality_data.copy(deep=True)

    assess_data_quality(
        mixed_quality_data,
        valid_request,
    )

    pd.testing.assert_frame_equal(
        mixed_quality_data,
        original,
    )


def test_quality_classification_deterministic(
    valid_request,
    mixed_quality_data,
):

    first, first_summary = assess_data_quality(
        mixed_quality_data,
        valid_request,
    )

    second, second_summary = assess_data_quality(
        mixed_quality_data,
        valid_request,
    )

    pd.testing.assert_frame_equal(first, second)

    assert first_summary == second_summary
