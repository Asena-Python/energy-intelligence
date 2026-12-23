import json

import pytest
from fastapi.testclient import TestClient

from api.main import create_app

pytestmark = [
    pytest.mark.integration,
    pytest.mark.requires_data,
    pytest.mark.requires_mlflow,
]


@pytest.fixture(scope="module")
def live_client():
    with TestClient(create_app()) as client:
        yield client


@pytest.mark.parametrize("path", [
    "/health",
    "/ready",
    "/api/v1/model/info",
    "/api/v1/pipeline/info",
])
def test_real_system_endpoint(live_client, path):
    assert live_client.get(path).status_code == 200


@pytest.mark.parametrize("end_date,hours", [
    ("2017-10-01", 24),
    ("2017-10-07", 168),
])
def test_real_inference(live_client, end_date, hours):
    response = live_client.post(
        "/api/v1/inference",
        json={
            "site_id": "Lamb",
            "building_id": "Lamb_assembly_Tasha",
            "start_date": "2017-10-01",
            "end_date": end_date,
        },
    )

    assert response.status_code == 200, response.text[:1000]

    result = response.json()

    assert len(result) == 9
    assert result["forecast_results"]["record_count"] == hours
    assert result["anomaly_results"]["record_count"] == hours

    json.dumps(result, allow_nan=False)
