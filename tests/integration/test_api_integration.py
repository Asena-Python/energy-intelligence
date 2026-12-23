import json
from unittest.mock import Mock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.dependencies import PipelineService

pytestmark = pytest.mark.integration


@pytest.fixture
def application():
    return create_app()


@pytest.fixture
def service(application):
    pipeline = Mock()

    pipeline.get_pipeline_info.return_value = {
        "pipeline_name": "Energy Intelligence",
        "model_metadata": {
            "model_name": "Synthetic_Model",
            "registry_version": "2",
            "alias": "champion",
        },
    }

    service = PipelineService(pipeline=pipeline)
    application.state.pipeline_service = service

    return service


@pytest.fixture
def client(application):
    return TestClient(
        application,
        raise_server_exceptions=False,
    )


@pytest.fixture
def payload():
    return {
        "site_id": "Lamb",
        "building_id": "Lamb_assembly_Tasha",
        "start_date": "2017-10-01",
        "end_date": "2017-10-07",
    }


@pytest.mark.parametrize("path", [
    "/", "/health", "/openapi.json", "/docs", "/redoc"
])
def test_public_endpoints(client, path):
    assert client.get(path).status_code == 200


def test_service_information(client):
    data = client.get("/").json()

    assert data["version"] == "1.0.0"
    assert data["live_data_enabled"] is False
    assert data["production_deployed"] is False


def test_health(client):
    assert client.get("/health").json()["status"] == "healthy"


@pytest.mark.parametrize("path", [
    "/ready",
    "/api/v1/model/info",
    "/api/v1/pipeline/info",
])
def test_uninitialized_service(client, path):
    response = client.get(path)

    assert response.status_code == 503
    assert response.json()["error"] == "service_unavailable"


def test_uninitialized_inference(client, payload):
    response = client.post(
        "/api/v1/inference", json=payload
    )

    assert response.status_code == 503


def test_readiness(client, service):
    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json()["pipeline_initialized"] is True


def test_model_information(client, service):
    response = client.get("/api/v1/model/info")

    assert response.status_code == 200
    assert response.json()["alias"] == "champion"


def test_pipeline_information(client, service):
    response = client.get("/api/v1/pipeline/info")

    assert response.status_code == 200
    assert "model_metadata" in response.json()


def test_request_headers(client):
    response = client.get("/health")

    UUID(response.headers["X-Request-ID"])

    assert float(
        response.headers["X-Process-Time-Seconds"]
    ) >= 0


def test_unique_request_ids(client):
    first = client.get("/health")
    second = client.get("/health")

    assert (
        first.headers["X-Request-ID"]
        != second.headers["X-Request-ID"]
    )


@pytest.mark.parametrize("changes", [
    {"site_id": ""},
    {"building_id": ""},
    {"start_date": "2017-09-30"},
    {"end_date": "2018-01-01"},
    {"start_date": "2017-10-08"},
    {"end_date": "invalid"},
    {"extra": True},
])
def test_invalid_inference(
    client, service, payload, changes
):
    response = client.post(
        "/api/v1/inference",
        json={**payload, **changes},
    )

    assert response.status_code == 422

    data = response.json()

    assert data["error"] == "request_validation_error"
    assert data["request_id"]
    assert data["details"]

    service.pipeline.run.assert_not_called()


def test_invalid_json(client, service):
    response = client.post(
        "/api/v1/inference",
        content="{invalid",
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422
    service.pipeline.run.assert_not_called()


def test_missing_body(client, service):
    response = client.post("/api/v1/inference")
    assert response.status_code == 422


def test_unknown_endpoint(client):
    assert client.get("/unknown").status_code == 404


def test_wrong_http_method(client):
    assert client.get("/api/v1/inference").status_code == 405


def test_openapi_contract(client):
    schema = client.get("/openapi.json").json()

    assert len(schema["paths"]) == 6
    assert "post" in schema["paths"]["/api/v1/inference"]

    responses = schema["paths"]["/api/v1/inference"][
        "post"
    ]["responses"]

    assert {"200", "422", "500", "503"} <= set(responses)


def test_successful_inference(
    client, service, payload, monkeypatch
):
    empty = {
        "columns": [],
        "record_count": 0,
        "records": [],
    }

    serialized = {
        "request_metadata": payload,
        "model_metadata": {},
        "data_quality_summary": {},
        "forecast_results": empty,
        "anomaly_results": empty,
        "anomaly_events": empty,
        "historical_risk_context": {},
        "inspection_recommendations": {},
        "execution_summary": {},
    }

    serializer = Mock(return_value=serialized)

    monkeypatch.setattr(
        "api.routes.serialize_pipeline_result",
        serializer,
    )

    response = client.post(
        "/api/v1/inference", json=payload
    )

    assert response.status_code == 200
    assert len(response.json()) == 9

    service.pipeline.run.assert_called_once()
    serializer.assert_called_once()

    json.dumps(response.json(), allow_nan=False)


def test_internal_error_and_recovery(
    client, service, payload
):
    service.pipeline.run.side_effect = RuntimeError(
        "Sensitive internal diagnostic"
    )

    response = client.post(
        "/api/v1/inference", json=payload
    )

    assert response.status_code == 500
    assert response.json()["error"] == "internal_error"
    assert "Sensitive internal diagnostic" not in response.text

    assert client.get("/health").status_code == 200


def test_pipeline_request_error(
    client, service, payload, monkeypatch
):
    validator = Mock(
        side_effect=ValueError("Invalid building request")
    )

    monkeypatch.setattr(
        "api.routes.validate_request", validator
    )

    response = client.post(
        "/api/v1/inference", json=payload
    )

    assert response.status_code == 422
    assert response.json()["error"] == "invalid_inference_request"

    service.pipeline.run.assert_not_called()


def test_lifecycle(monkeypatch):
    pipeline = Mock()
    constructor = Mock(return_value=pipeline)

    monkeypatch.setattr(
        "api.main.EnergyInferencePipeline",
        constructor,
    )

    application = create_app()

    assert application.state.pipeline_service is None

    with TestClient(application) as client:
        assert client.get("/ready").status_code == 200
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200

        constructor.assert_called_once()

    assert application.state.pipeline_service is None
