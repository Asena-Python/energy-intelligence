"""Validate reusable synthetic historical data fixtures."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from pipeline.input_validation import validate_request


pytestmark = pytest.mark.unit


def test_shared_request_valid(valid_request):

    validate_request(valid_request)

    assert valid_request.start_date == date(2017, 10, 1)
    assert valid_request.end_date == date(2017, 10, 1)


def test_clean_data_record_count(clean_historical_data):

    assert len(clean_historical_data) == 24


def test_clean_data_schema(clean_historical_data):

    expected = {
        "timestamp",
        "building_id",
        "site_id",
        "primaryspaceusage",
        "electricity_kwh",
        "electricity_imputed_flag",
        "missing_timestamp_flag",
    }

    assert set(clean_historical_data.columns) == expected


def test_clean_data_identity(
    clean_historical_data,
    valid_request,
):

    assert clean_historical_data["building_id"].eq(
        valid_request.building_id
    ).all()

    assert clean_historical_data["site_id"].eq(
        valid_request.site_id
    ).all()


def test_clean_data_timestamps(clean_historical_data):

    timestamps = clean_historical_data["timestamp"]

    assert timestamps.is_unique
    assert timestamps.is_monotonic_increasing
    assert timestamps.dt.tz is None

    assert timestamps.diff().dropna().eq(
        pd.Timedelta(hours=1)
    ).all()


def test_clean_consumption_valid(clean_historical_data):

    values = clean_historical_data["electricity_kwh"]

    assert np.isfinite(values).all()
    assert values.ge(0).all()


def test_clean_quality_flags(clean_historical_data):

    assert not clean_historical_data[
        "electricity_imputed_flag"
    ].any()

    assert not clean_historical_data[
        "missing_timestamp_flag"
    ].any()


def test_missing_consumption_fixture(mixed_quality_data):

    assert pd.isna(
        mixed_quality_data.loc[0, "electricity_kwh"]
    )


def test_infinite_consumption_fixture(mixed_quality_data):

    assert np.isinf(
        mixed_quality_data.loc[1, "electricity_kwh"]
    )


def test_negative_consumption_fixture(mixed_quality_data):

    assert mixed_quality_data.loc[
        2, "electricity_kwh"
    ] < 0


def test_imputed_consumption_fixture(mixed_quality_data):

    assert bool(
        mixed_quality_data.loc[
            3, "electricity_imputed_flag"
        ]
    )


def test_missing_timestamp_fixture(mixed_quality_data):

    assert bool(
        mixed_quality_data.loc[
            4, "missing_timestamp_flag"
        ]
    )


def test_unknown_quality_flag_fixture(mixed_quality_data):

    assert pd.isna(
        mixed_quality_data.loc[
            5, "electricity_imputed_flag"
        ]
    )


def test_observed_zero_fixture(mixed_quality_data):

    assert mixed_quality_data.loc[
        6, "electricity_kwh"
    ] == 0.0

    assert not mixed_quality_data.loc[
        6, "electricity_imputed_flag"
    ]


def test_missing_actual_fixture(missing_actual_data):

    assert len(missing_actual_data) == 24

    assert missing_actual_data[
        "electricity_kwh"
    ].isna().all()


def test_incomplete_hourly_fixture(incomplete_hourly_data):

    assert len(incomplete_hourly_data) == 22

    assert incomplete_hourly_data[
        "timestamp"
    ].is_unique


def test_zero_consumption_fixture(zero_consumption_data):

    assert len(zero_consumption_data) == 24

    assert zero_consumption_data[
        "electricity_kwh"
    ].eq(0).all()


def test_fixture_mutation_isolation(
    clean_historical_data,
    mixed_quality_data,
):

    assert clean_historical_data[
        "electricity_kwh"
    ].notna().all()

    assert np.isfinite(
        clean_historical_data["electricity_kwh"]
    ).all()

    assert not clean_historical_data[
        "electricity_imputed_flag"
    ].any()

    assert not clean_historical_data[
        "missing_timestamp_flag"
    ].any()

    assert not clean_historical_data.equals(
        mixed_quality_data
    )
