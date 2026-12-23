"""Pipeline lifecycle and dependency management."""

from dataclasses import dataclass, field
from threading import Lock

from fastapi import Request

from pipeline.orchestrator import EnergyInferencePipeline

from api.exceptions import ServiceUnavailableError


@dataclass
class PipelineService:
    pipeline: EnergyInferencePipeline
    lock: Lock = field(default_factory=Lock)

    def run(self, request):
        # Serialize access to the shared inference instance.
        with self.lock:
            return self.pipeline.run(request)

    def get_pipeline_info(self):
        with self.lock:
            return self.pipeline.get_pipeline_info()

    def get_model_info(self):
        return self.get_pipeline_info()["model_metadata"]


def get_pipeline_service(request: Request) -> PipelineService:
    service = getattr(
        request.app.state,
        "pipeline_service",
        None,
    )

    if service is None:
        raise ServiceUnavailableError(
            "The inference pipeline is not initialized."
        )

    return service
