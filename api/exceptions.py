"""Consistent API error responses."""

import logging

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.schemas import ErrorResponse

logger = logging.getLogger(__name__)


class APIError(Exception):
    status_code = 500
    error_code = "internal_error"


class InvalidInferenceRequest(APIError):
    status_code = 422
    error_code = "invalid_inference_request"


class ServiceUnavailableError(APIError):
    status_code = 503
    error_code = "service_unavailable"


def error_response(
    request,
    status_code,
    error,
    message,
    details=None,
):
    payload = ErrorResponse(
        error=error,
        message=message,
        request_id=getattr(
            request.state, "request_id", None
        ),
        details=details,
    )

    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(
            mode="json",
            exclude_none=True,
        ),
    )


async def api_error_handler(
    request: Request,
    exc: APIError,
):
    return error_response(
        request,
        exc.status_code,
        exc.error_code,
        str(exc),
    )


async def validation_error_handler(
    request: Request,
    exc: RequestValidationError,
):
    details = [
        {
            "location": list(error["loc"]),
            "message": error["msg"],
            "type": error["type"],
        }
        for error in exc.errors()
    ]

    return error_response(
        request,
        422,
        "request_validation_error",
        "The request does not satisfy the API contract.",
        details,
    )


async def unexpected_error_handler(
    request: Request,
    exc: Exception,
):
    logger.error(
        "Unexpected API error",
        exc_info=(type(exc), exc, exc.__traceback__),
    )

    return error_response(
        request,
        500,
        "internal_error",
        "An unexpected inference service error occurred.",
    )
