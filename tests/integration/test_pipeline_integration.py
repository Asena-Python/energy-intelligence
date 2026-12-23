"""Synthetic end-to-end integration tests."""

from copy import deepcopy
from dataclasses import replace
from unittest.mock import Mock

import json
import numpy as np
import pandas as pd
import pytest

import pipeline.orchestrator as orchestration

from pipeline.contracts import PipelineResult
from pipeline.config import FORECAST_OUTPUT_COLUMNS
from pipeline.result_validation import validate_pipeline_result
from pipeline.serialization import serialize_pipeline_result


pytestmark = pytest.mark.integration


@pytest.fixture
def pipeline_environment(
    monkeypatch,
    mock_forecaster,
    synthetic_feature_data,
    synthetic_threshold_registry,
    synthetic_risk_inventory,
    synthetic_inspection_plan,
    synthetic_data_quality_plan,
):
    resources = (
        synthetic_risk_inventory,
        synthetic_inspection_plan,
        synthetic_data_quality_plan,
    )

    model_loader = Mock(return_value=mock_forecaster)
    threshold_loader = Mock(return_value=synthetic_threshold_registry)
    risk_loader = Mock(return_value=resources)

    data_loader = Mock(
        side_effect=lambda request, feature_order:
            synthetic_feature_data.copy(deep=True)
    )

    monkeypatch.setattr(
        orchestration, "initialize_forecaster", model_loader
    )
    monkeypatch.setattr(
        orchestration, "initialize_threshold_registry", threshold_loader
    )
    monkeypatch.setattr(
        orchestration, "initialize_risk_resources", risk_loader
    )
    monkeypatch.setattr(
        orchestration, "load_historical_data", data_loader
    )

    engine = orchestration.EnergyInferencePipeline()

    return {
        "engine": engine,
        "model_loader": model_loader,
        "threshold_loader": threshold_loader,
        "risk_loader": risk_loader,
        "data_loader": data_loader,
        "model": mock_forecaster,
        "data": synthetic_feature_data,
    }


def test_pipeline_initialization(pipeline_environment):
    env = pipeline_environment
    engine = env["engine"]

    env["model_loader"].assert_called_once_with()
    env["threshold_loader"].assert_called_once_with()
    env["risk_loader"].assert_called_once_with()

    env["data_loader"].assert_not_called()

    assert engine.model is env["model"]
    assert engine.initialization_seconds >= 0
    assert len(engine.thresholds) == 1
    assert len(engine.risk_inventory) == 6
    assert len(engine.inspection_plan) == 2
    assert len(engine.data_quality_plan) == 2


def test_pipeline_information(pipeline_environment):
    info = pipeline_environment["engine"].get_pipeline_info()

    assert info["pipeline_name"] == "Energy Intelligence Inference Pipeline"
    assert info["pipeline_version"] == "1.0.0"
    assert info["execution_mode"] == "Historical Inference"
    assert info["model_alias"] == "champion"
    assert info["forecast_horizon_hours"] == 1

    assert info["threshold_registry_buildings"] == 1
    assert info["risk_inventory_buildings"] == 6
    assert info["inspection_plan_buildings"] == 2
    assert info["data_quality_plan_buildings"] == 2

    assert info["live_data_enabled"] is False
    assert info["retraining_enabled"] is False
    assert info["production_deployed"] is False

    json.dumps(info, allow_nan=False)


@pytest.mark.parametrize(
    "failed_loader",
    [
        "initialize_forecaster",
        "initialize_threshold_registry",
        "initialize_risk_resources",
    ],
)
def test_initialization_failure(
    monkeypatch, pipeline_environment, failed_loader
):
    loader = Mock(side_effect=RuntimeError("Synthetic initialization failure"))

    monkeypatch.setattr(orchestration, failed_loader, loader)

    with pytest.raises(RuntimeError, match="Synthetic initialization failure"):
        orchestration.EnergyInferencePipeline()


def test_complete_pipeline(pipeline_environment, valid_request):
    env = pipeline_environment
    result = env["engine"].run(valid_request)

    assert isinstance(result, PipelineResult)

    env["data_loader"].assert_called_once_with(
        valid_request, env["model"].feature_order
    )

    assert len(result.forecast_results) == 24
    assert len(result.anomaly_results) == 24

    assert result.forecast_results.columns.tolist() == list(
        FORECAST_OUTPUT_COLUMNS
    )

    pd.testing.assert_frame_equal(
        result.forecast_results,
        result.anomaly_results[list(FORECAST_OUTPUT_COLUMNS)],
    )

    assert result.request_metadata["building_id"] == valid_request.building_id
    assert result.request_metadata["site_id"] == valid_request.site_id
    assert result.request_metadata["date_range_inclusive"] is True
    assert result.request_metadata["timestamp_convention"] == "local"

    summary = result.execution_summary

    assert summary["execution_status"] == "Completed"
    assert summary["completed_stages"] == 8
    assert summary["records_dropped"] == 0
    assert summary["result_validation"]["validation_passed"] is True
    assert summary["result_validation"]["total_checks"] == 46
    assert all(summary["integrity"].values())

    report = validate_pipeline_result(result, valid_request)
    assert report["validation_passed"] is True


def test_pipeline_stage_timings(pipeline_environment, valid_request):
    result = pipeline_environment["engine"].run(valid_request)
    summary = result.execution_summary

    expected = [
        "request_validation",
        "historical_data_loading",
        "data_quality_assessment",
        "feature_preparation_forecasting",
        "forecast_output_evaluation",
        "anomaly_detection",
        "historical_risk_recommendations",
        "structured_result_assembly",
    ]

    timings = summary["stage_timings_seconds"]

    assert list(timings) == expected

    for value in timings.values():
        assert np.isfinite(value)
        assert value >= 0

    assert summary["result_validation_seconds"] >= 0
    assert summary["initialization_seconds"] >= 0
    assert summary["total_execution_seconds"] >= sum(timings.values())


@pytest.mark.parametrize(
    "residuals, expected_candidates, expected_events, expected_absolute",
    [
        (np.zeros(24), 0, 0, 0),
        (np.full(24, 3.0), 0, 0, 0),
        (np.full(24, 6.0), 24, 1, 144),
        (np.full(24, 12.0), 24, 1, 288),
        (np.full(24, -6.0), 24, 1, 144),
        (np.tile([6.0, -6.0], 12), 24, 24, 144),
        (np.tile([6.0, 0.0], 12), 12, 12, 72),
    ],
)
def test_end_to_end_anomaly_scenarios(
    pipeline_environment,
    valid_request,
    residuals,
    expected_candidates,
    expected_events,
    expected_absolute,
):
    env = pipeline_environment

    data = env["data"].copy(deep=True)
    data["electricity_kwh"] = 20.0 + residuals

    env["data_loader"].side_effect = None
    env["data_loader"].return_value = data

    env["model"].model.predict.side_effect = None
    env["model"].model.predict.return_value = np.full(24, 20.0)

    result = env["engine"].run(valid_request)

    summary = result.execution_summary["anomaly_summary"]

    assert summary["hourly_anomalies"]["anomaly_candidate_records"] == (
        expected_candidates
    )

    assert len(result.anomaly_events) == expected_events

    assert summary["hourly_anomalies"]["total_absolute_deviation_kwh"] == (
        pytest.approx(expected_absolute)
    )

    assert result.execution_summary["result_validation"]["validation_passed"]


@pytest.mark.parametrize(
    "scenario, loaded, valid",
    [
        ("clean", 24, 24),
        ("missing_actual", 24, 23),
        ("negative_actual", 24, 23),
        ("infinite_actual", 24, 23),
        ("imputed_actual", 24, 23),
        ("missing_timestamp_flag", 24, 23),
        ("unknown_quality_flag", 24, 23),
        ("observed_zero", 24, 24),
        ("missing_hours", 22, 22),
        ("all_unavailable", 24, 0),
    ],
)
def test_end_to_end_data_quality(
    pipeline_environment, valid_request, scenario, loaded, valid
):
    env = pipeline_environment
    data = env["data"].copy(deep=True)

    if scenario == "missing_actual":
        data.loc[0, "electricity_kwh"] = np.nan
    elif scenario == "negative_actual":
        data.loc[0, "electricity_kwh"] = -1
    elif scenario == "infinite_actual":
        data.loc[0, "electricity_kwh"] = np.inf
    elif scenario == "imputed_actual":
        data.loc[0, "electricity_imputed_flag"] = True
    elif scenario == "missing_timestamp_flag":
        data.loc[0, "missing_timestamp_flag"] = True
    elif scenario == "unknown_quality_flag":
        data.loc[0, "electricity_imputed_flag"] = pd.NA
    elif scenario == "observed_zero":
        data.loc[0, "electricity_kwh"] = 0
    elif scenario == "missing_hours":
        data = data.drop(index=[5, 12]).reset_index(drop=True)
    elif scenario == "all_unavailable":
        data["electricity_kwh"] = np.nan

    env["data_loader"].side_effect = None
    env["data_loader"].return_value = data

    result = env["engine"].run(valid_request)

    quality = result.data_quality_summary
    summary = result.execution_summary

    assert quality["loaded_records"] == loaded
    assert quality["valid_actual_records"] == valid
    assert quality["excluded_actual_records"] == loaded - valid
    assert quality["missing_hourly_records"] == 24 - loaded

    assert len(result.forecast_results) == loaded
    assert len(result.anomaly_results) == loaded

    assert summary["forecast_metrics"]["evaluated_records"] == valid

    assert summary["anomaly_summary"]["coverage"]["evaluated_records"] == valid

    unavailable = ~result.forecast_results["actual_available"]

    assert result.forecast_results.loc[
        unavailable, ["actual_kwh", "residual_kwh", "absolute_residual_kwh"]
    ].isna().all().all()

    if valid == 0:
        assert summary["forecast_metrics"]["mae_kwh"] is None
        assert summary["anomaly_summary"]["assessment_status"] == "Not Evaluated"

    assert summary["result_validation"]["validation_passed"] is True


def test_missing_threshold_integration(
    pipeline_environment, valid_request
):
    engine = pipeline_environment["engine"]
    engine.thresholds = engine.thresholds.iloc[:0].copy()

    result = engine.run(valid_request)

    summary = result.execution_summary["anomaly_summary"]

    assert summary["assessment_status"] == "Not Evaluated"
    assert summary["coverage"]["evaluated_records"] == 0
    assert summary["coverage"]["threshold_unavailable_records"] == 24

    assert result.anomaly_results["severity"].isna().all()
    assert result.anomaly_events.empty

    assert result.execution_summary["result_validation"]["validation_passed"]


@pytest.mark.parametrize(
    "row, priority, scored",
    [
        (0, "Critical", True),
        (1, "High", True),
        (2, "Moderate", True),
        (3, "Low", True),
        (4, "Insufficient Data", False),
        (5, "Not Evaluated", False),
    ],
)
def test_risk_priority_integration(
    pipeline_environment, valid_request, row, priority, scored
):
    env = pipeline_environment
    engine = env["engine"]

    building = engine.risk_inventory.iloc[row]["building_id"]
    request = replace(valid_request, building_id=building)

    data = env["data"].copy(deep=True)
    data["building_id"] = building

    env["data_loader"].side_effect = None
    env["data_loader"].return_value = data

    result = engine.run(request)

    assessment = result.historical_risk_context["assessment"]

    assert assessment["inspection_priority"] == priority
    assert assessment["risk_score_available"] is scored

    assert result.inspection_recommendations["building_id"] == building
    assert result.inspection_recommendations["inspection_priority"] == priority

    assert result.execution_summary["result_validation"]["validation_passed"]


def test_repeated_pipeline_execution(
    pipeline_environment, valid_request
):
    env = pipeline_environment
    engine = env["engine"]

    first = engine.run(valid_request)
    second = engine.run(valid_request)

    assert env["model_loader"].call_count == 1
    assert env["threshold_loader"].call_count == 1
    assert env["risk_loader"].call_count == 1
    assert env["data_loader"].call_count == 2

    pd.testing.assert_frame_equal(
        first.forecast_results, second.forecast_results
    )
    pd.testing.assert_frame_equal(
        first.anomaly_results, second.anomaly_results
    )
    pd.testing.assert_frame_equal(
        first.anomaly_events, second.anomaly_events
    )

    assert first.historical_risk_context == second.historical_risk_context
    assert first.inspection_recommendations == second.inspection_recommendations


def test_pipeline_resource_nonmutation(
    pipeline_environment, valid_request
):
    env = pipeline_environment
    engine = env["engine"]

    frames = [
        env["data"],
        engine.thresholds,
        engine.risk_inventory,
        engine.inspection_plan,
        engine.data_quality_plan,
    ]

    originals = [frame.copy(deep=True) for frame in frames]

    engine.run(valid_request)

    for frame, original in zip(frames, originals):
        pd.testing.assert_frame_equal(frame, original)


def test_pipeline_serialization_integration(
    pipeline_environment, valid_request
):
    result = pipeline_environment["engine"].run(valid_request)

    payload = serialize_pipeline_result(result, valid_request)

    restored = json.loads(
        json.dumps(payload, allow_nan=False)
    )

    assert restored == payload
    assert restored["forecast_results"]["record_count"] == 24
    assert restored["anomaly_results"]["record_count"] == 24
    assert restored["anomaly_events"]["record_count"] == len(result.anomaly_events)

    assert restored["execution_summary"]["serialization"][
        "result_validation_passed"
    ] is True


def test_invalid_request_stops_before_loading(
    pipeline_environment, valid_request
):
    env = pipeline_environment
    request = replace(valid_request, building_id="Invalid Building")

    with pytest.raises(ValueError):
        env["engine"].run(request)

    env["data_loader"].assert_not_called()
    env["model"].model.predict.assert_not_called()


@pytest.mark.parametrize(
    "stage",
    [
        "load_historical_data",
        "assess_data_quality",
        "generate_forecasts",
        "build_forecast_output",
        "calculate_forecast_metrics",
        "generate_anomaly_output",
        "generate_risk_output",
        "validate_pipeline_result",
    ],
)
def test_stage_failure_propagation(
    monkeypatch, pipeline_environment, valid_request, stage
):
    failure = Mock(
        side_effect=RuntimeError(f"Synthetic failure: {stage}")
    )

    monkeypatch.setattr(orchestration, stage, failure)

    with pytest.raises(RuntimeError, match=f"Synthetic failure: {stage}"):
        pipeline_environment["engine"].run(valid_request)

    failure.assert_called_once()


@pytest.mark.parametrize(
    "failure, message",
    [
        ("record_count", "Pipeline hourly record accounting failed"),
        ("index", "Forecast and anomaly index mismatch"),
        ("timestamp", "Pipeline identity mismatch: timestamp"),
        ("building_id", "Pipeline identity mismatch: building_id"),
        ("site_id", "Pipeline identity mismatch: site_id"),
    ],
)
def test_orchestration_integrity_guards(
    monkeypatch,
    pipeline_environment,
    valid_request,
    failure,
    message,
):
    original = orchestration.generate_anomaly_output

    def corrupted_output(*args, **kwargs):
        anomalies, events, summary = original(*args, **kwargs)
        anomalies = anomalies.copy(deep=True)

        if failure == "record_count":
            anomalies = anomalies.iloc[:-1]
        elif failure == "index":
            anomalies.index = pd.RangeIndex(100, 100 + len(anomalies))
        elif failure == "timestamp":
            anomalies.loc[anomalies.index[0], "timestamp"] += pd.Timedelta(hours=1)
        else:
            anomalies.loc[anomalies.index[0], failure] = "Wrong_ID"

        return anomalies, events, summary

    monkeypatch.setattr(
        orchestration, "generate_anomaly_output", corrupted_output
    )

    with pytest.raises(RuntimeError, match=message):
        pipeline_environment["engine"].run(valid_request)


def test_recovery_after_failed_request(
    pipeline_environment, valid_request
):
    env = pipeline_environment

    invalid = replace(valid_request, site_id="Invalid Site")

    with pytest.raises(ValueError):
        env["engine"].run(invalid)

    result = env["engine"].run(valid_request)

    assert result.execution_summary["result_validation"]["validation_passed"]
    assert env["model_loader"].call_count == 1
