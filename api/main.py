"""FastAPI application and lifecycle."""

from contextlib import asynccontextmanager
from uuid import uuid4
import logging
import time

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError

from api.config import (
    API_TITLE,
    API_VERSION,
    API_DESCRIPTION,
    API_PREFIX,
    OPENAPI_TAGS,
)
from api.dependencies import PipelineService
from api.exceptions import (
    APIError,
    api_error_handler,
    validation_error_handler,
    unexpected_error_handler,
)
from api.routes import system_router, api_router

from pipeline.orchestrator import EnergyInferencePipeline

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline_service = None

    try:
        pipeline = EnergyInferencePipeline()

        app.state.pipeline_service = PipelineService(
            pipeline=pipeline
        )

        logger.info("Inference pipeline initialized.")

        yield

    finally:
        app.state.pipeline_service = None
        logger.info("Inference pipeline released.")


def create_app() -> FastAPI:
    application = FastAPI(
        title=API_TITLE,
        version=API_VERSION,
        description=API_DESCRIPTION,
        openapi_tags=OPENAPI_TAGS,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    application.state.pipeline_service = None

    application.add_exception_handler(
        APIError,
        api_error_handler,
    )

    application.add_exception_handler(
        RequestValidationError,
        validation_error_handler,
    )

    application.add_exception_handler(
        Exception,
        unexpected_error_handler,
    )

    @application.middleware("http")
    async def request_metadata(
        request: Request,
        call_next,
    ):
        request.state.request_id = str(uuid4())

        start = time.perf_counter()
        response = await call_next(request)

        response.headers["X-Request-ID"] = (
            request.state.request_id
        )

        response.headers["X-Process-Time-Seconds"] = (
            f"{time.perf_counter() - start:.6f}"
        )

        return response

    application.include_router(system_router)

    application.include_router(
        api_router,
        prefix=API_PREFIX,
    )

    return application


app = create_app()
