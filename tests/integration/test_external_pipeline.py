"""Opt-in integration tests using historical data and MLflow."""

from dataclasses import replace
from datetime import date

import json
import numpy as np
import pandas as pd
import pytest

from pipeline.orchestrator import EnergyInferencePipeline
from pipeline.result_validation import validate_pipeline_result
from pipeline.serialization import serialize_pipeline_result


pytestmark = [
    pytest.mark.integration,
    pytest.mark.requires_data,
    pytest.mark.requires_mlflow,
]


@pytest.fixture(scope="module")
def external_pipeline(
    require_historical_data,
    require_mlflow_server,
):
    return EnergyInferencePipeline()


def test_external_resource_initialization(external_pipeline):
    info = external_pipeline.get_pipeline_info()

    assert info["threshold_registry_buildings"] > 0
    assert info["risk_inventory_buildings"] == 1578
    assert info["inspection_plan_buildings"] > 0
    assert info["data_quality_plan_buildings"] > 0

    assert info["model_alias"] == "champion"
    assert info["forecast_horizon_hours"] == 1


@pytest.mark.parametrize(
    "days, expected_hours",
    [(1, 24), (7, 168)],
)
def test_real_historical_inference(
    external_pipeline, valid_request, days, expected_hours
):
    request = replace(
        valid_request,
        end_date=date(2017, 10, days),
    )

    result = external_pipeline.run(request)

    assert len(result.forecast_results) == expected_hours
    assert len(result.anomaly_results) == expected_hours

    assert np.isfinite(
        result.forecast_results["predicted_kwh"]
    ).all()

    assert result.forecast_results["predicted_kwh"].ge(0).all()

    assert result.execution_summary["completed_stages"] == 8
    assert result.execution_summary["records_dropped"] == 0

    validation = validate_pipeline_result(result, request)

    assert validation["validation_passed"] is True
    assert validation["total_checks"] == 46

    payload = serialize_pipeline_result(result, request)

    assert json.loads(
        json.dumps(payload, allow_nan=False)
    ) == payload


def test_real_model_repeatability(
    external_pipeline, valid_request
):
    first = external_pipeline.run(valid_request)
    second = external_pipeline.run(valid_request)

    pd.testing.assert_frame_equal(
        first.forecast_results,
        second.forecast_results,
    )

    pd.testing.assert_frame_equal(
        first.anomaly_results,
        second.anomaly_results,
    )

    pd.testing.assert_frame_equal(
        first.anomaly_events,
        second.anomaly_events,
    )

    assert first.historical_risk_context == second.historical_risk_context


@pytest.mark.slow
def test_full_historical_test_window(
    external_pipeline, valid_request
):
    request = replace(
        valid_request,
        start_date=date(2017, 10, 1),
        end_date=date(2017, 12, 31),
    )

    result = external_pipeline.run(request)

    assert len(result.forecast_results) == 2208
    assert len(result.anomaly_results) == 2208

    assert result.execution_summary["result_validation"]["validation_passed"]
