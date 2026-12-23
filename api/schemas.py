"""Request and response contracts."""

from datetime import date
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pipeline.config import TEST_START_DATE, TEST_END_DATE
from pipeline.contracts import PipelineRequest


class InferenceRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={
            "examples": [
                {
                    "site_id": "Lamb",
                    "building_id": "Lamb_assembly_Tasha",
                    "start_date": "2017-10-01",
                    "end_date": "2017-10-07",
                }
            ]
        },
    )

    site_id: str = Field(min_length=1, max_length=128)
    building_id: str = Field(min_length=1, max_length=256)

    start_date: date = Field(
        description="Inclusive historical start date."
    )

    end_date: date = Field(
        description="Inclusive historical end date."
    )

    @model_validator(mode="after")
    def validate_date_range(self) -> Self:
        if self.start_date > self.end_date:
            raise ValueError(
                "start_date must not be later than end_date."
            )

        if (
            self.start_date < TEST_START_DATE
            or self.end_date > TEST_END_DATE
        ):
            raise ValueError(
                f"Dates must be within {TEST_START_DATE} "
                f"and {TEST_END_DATE}."
            )

        return self

    def to_pipeline_request(self) -> PipelineRequest:
        return PipelineRequest(
            site_id=self.site_id,
            building_id=self.building_id,
            start_date=self.start_date,
            end_date=self.end_date,
        )


class DataFramePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    columns: list[str]
    record_count: int = Field(ge=0)
    records: list[dict[str, Any]]

    @model_validator(mode="after")
    def validate_record_count(self) -> Self:
        if self.record_count != len(self.records):
            raise ValueError("Record count mismatch.")

        return self


class InferenceResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_metadata: dict[str, Any]
    model_metadata: dict[str, Any]
    data_quality_summary: dict[str, Any]

    forecast_results: DataFramePayload
    anomaly_results: DataFramePayload
    anomaly_events: DataFramePayload

    historical_risk_context: dict[str, Any]
    inspection_recommendations: dict[str, Any]
    execution_summary: dict[str, Any]


class ServiceInfo(BaseModel):
    service: str
    version: str
    execution_mode: str
    documentation: str
    openapi: str
    live_data_enabled: bool
    production_deployed: bool


class HealthResponse(BaseModel):
    status: Literal["healthy"]
    service: str
    version: str


class ReadinessResponse(BaseModel):
    status: Literal["ready"]
    pipeline_initialized: bool


class ErrorResponse(BaseModel):
    error: str
    message: str
    request_id: str | None = None
    details: list[dict[str, Any]] | None = None
