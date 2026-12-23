from datetime import date

import pytest
from pydantic import ValidationError

from api.schemas import (
    InferenceRequest,
    DataFramePayload,
    InferenceResponse,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def payload():
    return {
        "site_id": "Lamb",
        "building_id": "Lamb_assembly_Tasha",
        "start_date": "2017-10-01",
        "end_date": "2017-10-07",
    }


def test_valid_request(payload):
    request = InferenceRequest.model_validate(payload)
    assert request.site_id == "Lamb"
    assert request.start_date == date(2017, 10, 1)


def test_pipeline_request_conversion(payload):
    request = InferenceRequest.model_validate(payload)
    converted = request.to_pipeline_request()

    assert converted.site_id == request.site_id
    assert converted.building_id == request.building_id
    assert converted.start_date == request.start_date
    assert converted.end_date == request.end_date


@pytest.mark.parametrize("changes", [
    {"site_id": ""},
    {"site_id": "   "},
    {"site_id": None},
    {"site_id": 123},
    {"site_id": "x" * 129},
    {"building_id": ""},
    {"building_id": "   "},
    {"building_id": None},
    {"building_id": 123},
    {"building_id": "x" * 257},
    {"start_date": "2017-09-30"},
    {"end_date": "2018-01-01"},
    {"start_date": "2017-10-08"},
    {"start_date": "invalid"},
    {"end_date": "invalid"},
    {"start_date": None},
    {"end_date": None},
    {"unexpected": True},
])
def test_invalid_request(payload, changes):
    with pytest.raises(ValidationError):
        InferenceRequest.model_validate({
            **payload, **changes
        })


@pytest.mark.parametrize("field", [
    "site_id", "building_id", "start_date", "end_date"
])
def test_missing_required_field(payload, field):
    payload.pop(field)

    with pytest.raises(ValidationError):
        InferenceRequest.model_validate(payload)


@pytest.mark.parametrize("start,end", [
    ("2017-10-01", "2017-10-01"),
    ("2017-12-31", "2017-12-31"),
    ("2017-10-01", "2017-12-31"),
])
def test_valid_date_boundaries(payload, start, end):
    request = InferenceRequest.model_validate({
        **payload,
        "start_date": start,
        "end_date": end,
    })

    assert request.start_date <= request.end_date


def test_whitespace_normalization(payload):
    payload["site_id"] = " Lamb "
    request = InferenceRequest.model_validate(payload)
    assert request.site_id == "Lamb"


def test_empty_dataframe():
    frame = DataFramePayload(
        columns=["timestamp"],
        record_count=0,
        records=[],
    )

    assert frame.record_count == 0


def test_nonempty_dataframe():
    frame = DataFramePayload(
        columns=["value"],
        record_count=1,
        records=[{"value": 12.5}],
    )

    assert frame.records[0]["value"] == 12.5


@pytest.mark.parametrize("count", [-1, 0, 2])
def test_invalid_dataframe_count(count):
    with pytest.raises(ValidationError):
        DataFramePayload(
            columns=["value"],
            record_count=count,
            records=[{"value": 1}],
        )


def test_response_contract():
    assert len(InferenceResponse.model_fields) == 9
