"""Smoke tests for the automated testing environment."""

from datetime import date
from importlib.metadata import version

import pytest

from pipeline.config import (
    EXPECTED_FEATURE_COUNT,
    FORECAST_HORIZON_HOURS,
    TEST_START_DATE,
    TEST_END_DATE,
)

from pipeline.contracts import PipelineRequest
from pipeline.input_validation import validate_request


pytestmark = pytest.mark.unit


@pytest.fixture
def valid_request():
    """Return a valid historical inference request."""

    return PipelineRequest(
        site_id="Lamb",
        building_id="Lamb_assembly_Tasha",
        start_date=date(2017, 10, 1),
        end_date=date(2017, 10, 7),
    )


def test_pytest_available():

    assert version("pytest")


def test_pytest_cov_available():

    assert version("pytest-cov")


def test_coverage_available():

    assert version("coverage")


def test_pipeline_feature_count():

    assert EXPECTED_FEATURE_COUNT == 47


def test_forecast_horizon():

    assert FORECAST_HORIZON_HOURS == 1


def test_supported_date_range():

    assert TEST_START_DATE == date(2017, 10, 1)
    assert TEST_END_DATE == date(2017, 12, 31)


def test_request_fixture(valid_request):

    assert isinstance(valid_request, PipelineRequest)
    assert valid_request.site_id == "Lamb"


def test_valid_request_accepted(valid_request):

    validate_request(valid_request)


@pytest.mark.parametrize(
    "invalid_site",
    ["", " ", "../Lamb", None, 123],
)
def test_invalid_site_rejected(
    valid_request,
    invalid_site,
):

    request = PipelineRequest(
        site_id=invalid_site,
        building_id=valid_request.building_id,
        start_date=valid_request.start_date,
        end_date=valid_request.end_date,
    )

    with pytest.raises((ValueError, TypeError)):

        validate_request(request)
