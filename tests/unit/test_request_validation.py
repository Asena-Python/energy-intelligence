"""Unit tests for historical inference request validation."""

from dataclasses import replace
from datetime import date, datetime, timedelta

import pytest

from pipeline.config import (
    TEST_START_DATE,
    TEST_END_DATE,
)

from pipeline.input_validation import validate_request


pytestmark = pytest.mark.unit


def test_valid_request(valid_request):

    assert validate_request(valid_request) is valid_request


@pytest.mark.parametrize(
    "value",
    [None, {}, [], "request", 123, True],
)
def test_invalid_request_type(value):

    with pytest.raises(
        TypeError,
        match="Request must be a PipelineRequest instance",
    ):
        validate_request(value)


@pytest.mark.parametrize(
    "field",
    ["site_id", "building_id"],
)
@pytest.mark.parametrize(
    "value",
    [None, 123, 1.5, True, [], {}],
)
def test_invalid_identifier_type(
    valid_request,
    field,
    value,
):

    request = replace(
        valid_request,
        **{field: value},
    )

    with pytest.raises(
        TypeError,
        match=f"{field} must be a string",
    ):
        validate_request(request)


@pytest.mark.parametrize(
    "field",
    ["site_id", "building_id"],
)
@pytest.mark.parametrize(
    "value",
    ["", " ", " Lamb", "Lamb ", "\tLamb", "Lamb\n"],
)
def test_invalid_identifier_whitespace(
    valid_request,
    field,
    value,
):

    request = replace(
        valid_request,
        **{field: value},
    )

    with pytest.raises(
        ValueError,
        match=f"Invalid {field}: empty or surrounding whitespace",
    ):
        validate_request(request)


@pytest.mark.parametrize(
    "field",
    ["site_id", "building_id"],
)
@pytest.mark.parametrize(
    "value",
    [
        "../Lamb",
        "Lamb/Building",
        "Lamb\\Building",
        "Lamb.Building",
        "Lamb Building",
        "Lamb@Building",
        "Lamb:Building",
        "Lamb*",
        "Lamb?",
        "Lamb;Building",
        "Lamb\nBuilding",
        "B\u0131na",
    ],
)
def test_invalid_identifier_format(
    valid_request,
    field,
    value,
):

    request = replace(
        valid_request,
        **{field: value},
    )

    with pytest.raises(
        ValueError,
        match=f"Invalid identifier format: {field}",
    ):
        validate_request(request)


@pytest.mark.parametrize(
    "value",
    [
        "Lamb",
        "Building_01",
        "Building-01",
        "SITE_123",
        "site-01_building-02",
        "123",
    ],
)
def test_valid_identifier_format(
    valid_request,
    value,
):

    request = replace(
        valid_request,
        site_id=value,
        building_id=value,
    )

    assert validate_request(request) is request


@pytest.mark.parametrize(
    "field",
    ["start_date", "end_date"],
)
@pytest.mark.parametrize(
    "value",
    [
        None,
        "2017-10-01",
        20171001,
        1.5,
        True,
        datetime(2017, 10, 1),
    ],
)
def test_invalid_date_type(
    valid_request,
    field,
    value,
):

    request = replace(
        valid_request,
        **{field: value},
    )

    with pytest.raises(
        TypeError,
        match=f"{field} must be a datetime.date instance",
    ):
        validate_request(request)


def test_reversed_date_range(valid_request):

    request = replace(
        valid_request,
        start_date=date(2017, 10, 2),
        end_date=date(2017, 10, 1),
    )

    with pytest.raises(
        ValueError,
        match="Start date must not exceed end date",
    ):
        validate_request(request)


@pytest.mark.parametrize(
    "start, end",
    [
        (TEST_START_DATE, TEST_START_DATE),
        (TEST_END_DATE, TEST_END_DATE),
        (TEST_START_DATE, TEST_END_DATE),
        (date(2017, 10, 31), date(2017, 11, 1)),
        (date(2017, 11, 30), date(2017, 12, 1)),
        (date(2017, 11, 1), date(2017, 11, 7)),
    ],
)
def test_valid_date_boundaries(
    valid_request,
    start,
    end,
):

    request = replace(
        valid_request,
        start_date=start,
        end_date=end,
    )

    assert validate_request(request) is request


@pytest.mark.parametrize(
    "start, end",
    [
        (
            TEST_START_DATE - timedelta(days=1),
            TEST_START_DATE,
        ),
        (
            TEST_END_DATE,
            TEST_END_DATE + timedelta(days=1),
        ),
        (
            TEST_START_DATE - timedelta(days=1),
            TEST_END_DATE + timedelta(days=1),
        ),
        (
            date(2016, 1, 1),
            date(2016, 12, 31),
        ),
        (
            date(2018, 1, 1),
            date(2018, 1, 7),
        ),
    ],
)
def test_outside_historical_test_period(
    valid_request,
    start,
    end,
):

    request = replace(
        valid_request,
        start_date=start,
        end_date=end,
    )

    with pytest.raises(
        ValueError,
        match="Requested dates are outside the historical test period",
    ):
        validate_request(request)


def test_request_validation_does_not_mutate(
    valid_request,
):

    original = replace(valid_request)

    result = validate_request(valid_request)

    assert result == original
    assert valid_request == original
    assert result is valid_request


def test_request_validation_is_deterministic(
    valid_request,
):

    first = validate_request(valid_request)
    second = validate_request(valid_request)

    assert first == second
    assert first is second
