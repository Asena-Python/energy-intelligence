"""REST API endpoints."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends

from api.config import API_TITLE, API_VERSION
from api.dependencies import (
    PipelineService,
    get_pipeline_service,
)
from api.exceptions import InvalidInferenceRequest
from api.schemas import (
    ErrorResponse,
    HealthResponse,
    InferenceRequest,
    InferenceResponse,
    ReadinessResponse,
    ServiceInfo,
)

from pipeline.config import (
    EXECUTION_MODE,
    LIVE_DATA_ENABLED,
    PRODUCTION_DEPLOYED,
)
from pipeline.input_validation import validate_request
from pipeline.serialization import serialize_pipeline_result


system_router = APIRouter(tags=["System"])
api_router = APIRouter()

ServiceDependency = Annotated[
    PipelineService,
    Depends(get_pipeline_service),
]

SERVICE_ERRORS = {
    503: {"model": ErrorResponse},
    500: {"model": ErrorResponse},
}


@system_router.get(
    "/",
    response_model=ServiceInfo,
    summary="Get API service information",
)
def service_info():
    return ServiceInfo(
        service=API_TITLE,
        version=API_VERSION,
        execution_mode=EXECUTION_MODE,
        documentation="/docs",
        openapi="/openapi.json",
        live_data_enabled=LIVE_DATA_ENABLED,
        production_deployed=PRODUCTION_DEPLOYED,
    )


@system_router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check service liveness",
)
def health():
    return HealthResponse(
        status="healthy",
        service=API_TITLE,
        version=API_VERSION,
    )


@system_router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses=SERVICE_ERRORS,
    summary="Check pipeline readiness",
)
def readiness(service: ServiceDependency):
    return ReadinessResponse(
        status="ready",
        pipeline_initialized=True,
    )


@api_router.get(
    "/model/info",
    tags=["Model"],
    response_model=dict[str, Any],
    responses=SERVICE_ERRORS,
    summary="Get forecasting model metadata",
)
def model_info(service: ServiceDependency):
    return service.get_model_info()


@api_router.get(
    "/pipeline/info",
    tags=["Pipeline"],
    response_model=dict[str, Any],
    responses=SERVICE_ERRORS,
    summary="Get inference pipeline metadata",
)
def pipeline_info(service: ServiceDependency):
    return service.get_pipeline_info()


@api_router.post(
    "/inference",
    tags=["Inference"],
    response_model=InferenceResponse,
    responses={
        **SERVICE_ERRORS,
        422: {"model": ErrorResponse},
    },
    summary="Run historical energy inference",
    description=(
        "Execute forecasting, anomaly detection, "
        "historical risk assessment and inspection "
        "recommendations for a selected building "
        "and inclusive historical date range."
    ),
)
def inference(
    payload: InferenceRequest,
    service: ServiceDependency,
):
    request = payload.to_pipeline_request()

    try:
        validate_request(request)
    except (ValueError, TypeError) as exc:
        raise InvalidInferenceRequest(str(exc)) from exc

    result = service.run(request)

    serialized = serialize_pipeline_result(
        result,
        request,
    )

    return InferenceResponse.model_validate(serialized)
