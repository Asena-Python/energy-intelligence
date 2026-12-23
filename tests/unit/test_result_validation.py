"""Tests for independent pipeline result validation."""

from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pipeline.contracts import PipelineResult
from pipeline.config import FORECAST_OUTPUT_COLUMNS
from pipeline.result_validation import (
    EXPECTED_RESULT_FIELDS,
    METADATA_FIELDS,
    DATAFRAME_FIELDS,
    validate_pipeline_result,
)
from pipeline.forecast_output import calculate_forecast_metrics
from pipeline.anomaly_output import generate_anomaly_output
from pipeline.risk_output import generate_risk_output


pytestmark = pytest.mark.unit


@pytest.fixture
def synthetic_pipeline_result(
    valid_request,
    mixed_anomaly_forecasts,
    synthetic_threshold_registry,
    synthetic_risk_inventory,
    synthetic_inspection_plan,
    synthetic_data_quality_plan,
):
    forecasts = mixed_anomaly_forecasts.copy(deep=True)

    anomalies, events, anomaly_summary = generate_anomaly_output(
        forecasts,
        synthetic_threshold_registry,
        valid_request,
    )

    risk, recommendations, risk_summary = generate_risk_output(
        valid_request,
        synthetic_risk_inventory,
        synthetic_inspection_plan,
        synthetic_data_quality_plan,
    )

    loaded = len(forecasts)
    valid = int(forecasts["actual_available"].sum())

    return PipelineResult(
        request_metadata={
            "building_id": valid_request.building_id,
            "site_id": valid_request.site_id,
            "start_date": valid_request.start_date.isoformat(),
            "end_date": valid_request.end_date.isoformat(),
        },
        model_metadata={
            "registry_version": "2",
            "input_features": 47,
            "forecast_horizon_hours": 1,
        },
        data_quality_summary={
            "expected_hourly_records": 24,
            "loaded_records": loaded,
            "missing_hourly_records": 24 - loaded,
            "valid_actual_records": valid,
            "excluded_actual_records": loaded - valid,
        },
        forecast_results=forecasts,
        anomaly_results=anomalies,
        anomaly_events=events,
        historical_risk_context=risk,
        inspection_recommendations=recommendations,
        execution_summary={
            "loaded_records": loaded,
            "forecast_records": loaded,
            "anomaly_records": len(anomalies),
            "anomaly_events": len(events),
            "forecast_metrics": calculate_forecast_metrics(forecasts),
            "anomaly_summary": anomaly_summary,
            "risk_summary": risk_summary,
            "records_dropped": 0,
            "execution_status": "Completed",
            "completed_stages": 8,
            "integrity": {"records_preserved": True},
            "methodology": {
                "risk_score_recalculated": False,
                "retraining_performed": False,
                "live_data_enabled": False,
                "confirmed_fault_detection": False,
                "energy_savings_estimated": False,
                "production_deployed": False,
            },
        },
    )


def test_valid_pipeline_result(
    synthetic_pipeline_result, valid_request
):
    report = validate_pipeline_result(
        synthetic_pipeline_result, valid_request
    )

    assert report["validation_passed"] is True
    assert report["total_checks"] == 46
    assert report["passed_checks"] == 46
    assert report["failed_checks"] == 0
    assert report["result_contract_fields"] == 9
    assert report["metadata_fields"] == 6
    assert report["dataframe_fields"] == 3
    assert report["forecast_records"] == 24
    assert report["anomaly_records"] == 24
    assert report["anomaly_events"] == 5
    assert all(report["checks"].values())


def test_invalid_request(synthetic_pipeline_result):
    with pytest.raises(TypeError):
        validate_pipeline_result(
            synthetic_pipeline_result, None
        )


@pytest.mark.parametrize("value", [None, {}, [], 123, "result"])
def test_invalid_result_type(value, valid_request):
    with pytest.raises(TypeError, match="PipelineResult"):
        validate_pipeline_result(value, valid_request)


def test_unexpected_contract(
    synthetic_pipeline_result, valid_request
):
    with patch(
        "pipeline.result_validation.EXPECTED_RESULT_FIELDS",
        ("invalid_field",),
    ):
        with pytest.raises(RuntimeError, match="Unexpected pipeline result contract"):
            validate_pipeline_result(
                synthetic_pipeline_result, valid_request
            )


@pytest.mark.parametrize("field", METADATA_FIELDS)
@pytest.mark.parametrize("value", [None, [], 123, "metadata"])
def test_invalid_metadata_type(
    synthetic_pipeline_result, valid_request, field, value
):
    setattr(synthetic_pipeline_result, field, value)

    with pytest.raises(TypeError, match="must be a dictionary"):
        validate_pipeline_result(
            synthetic_pipeline_result, valid_request
        )


@pytest.mark.parametrize("field", METADATA_FIELDS)
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_metadata(
    synthetic_pipeline_result, valid_request, field, value
):
    getattr(synthetic_pipeline_result, field)["invalid"] = value

    with pytest.raises(ValueError):
        validate_pipeline_result(
            synthetic_pipeline_result, valid_request
        )


@pytest.mark.parametrize("field", DATAFRAME_FIELDS)
@pytest.mark.parametrize("value", [None, [], {}, 123])
def test_invalid_dataframe_type(
    synthetic_pipeline_result, valid_request, field, value
):
    setattr(synthetic_pipeline_result, field, value)

    with pytest.raises(TypeError, match="must be a DataFrame"):
        validate_pipeline_result(
            synthetic_pipeline_result, valid_request
        )


@pytest.mark.parametrize("field", DATAFRAME_FIELDS)
def test_duplicate_dataframe_columns(
    synthetic_pipeline_result, valid_request, field
):
    frame = getattr(synthetic_pipeline_result, field)

    setattr(
        synthetic_pipeline_result,
        field,
        pd.concat([frame, frame[["building_id"]]], axis=1),
    )

    with pytest.raises(RuntimeError, match="Duplicate columns"):
        validate_pipeline_result(
            synthetic_pipeline_result, valid_request
        )


@pytest.mark.parametrize(
    "field", ["forecast_results", "anomaly_results"]
)
def test_empty_hourly_output(
    synthetic_pipeline_result, valid_request, field
):
    frame = getattr(synthetic_pipeline_result, field)
    setattr(synthetic_pipeline_result, field, frame.iloc[:0])

    with pytest.raises(RuntimeError, match="Hourly pipeline outputs cannot be empty"):
        validate_pipeline_result(
            synthetic_pipeline_result, valid_request
        )


@pytest.mark.parametrize("column", FORECAST_OUTPUT_COLUMNS)
def test_missing_forecast_column(
    synthetic_pipeline_result, valid_request, column
):
    result = synthetic_pipeline_result
    result.forecast_results = result.forecast_results.drop(columns=column)

    with pytest.raises(RuntimeError, match="Unexpected forecast output schema"):
        validate_pipeline_result(result, valid_request)


def test_forecast_column_order(
    synthetic_pipeline_result, valid_request
):
    result = synthetic_pipeline_result
    result.forecast_results = result.forecast_results.iloc[:, ::-1]

    with pytest.raises(RuntimeError, match="Unexpected forecast output schema"):
        validate_pipeline_result(result, valid_request)


@pytest.mark.parametrize(
    "field", ["forecast_results", "anomaly_results"]
)
@pytest.mark.parametrize("column", ["building_id", "site_id"])
@pytest.mark.parametrize("value", ["Wrong_ID", None])
def test_hourly_identity(
    synthetic_pipeline_result, valid_request, field, column, value
):
    frame = getattr(synthetic_pipeline_result, field)
    frame.loc[frame.index[0], column] = value

    with pytest.raises(RuntimeError, match="Incorrect .* identity"):
        validate_pipeline_result(
            synthetic_pipeline_result, valid_request
        )


@pytest.mark.parametrize(
    "field", ["forecast_results", "anomaly_results"]
)
@pytest.mark.parametrize(
    "failure, message",
    [
        ("dtype", "timestamp type"),
        ("timezone", "timestamps"),
        ("missing", "timestamps"),
        ("duplicate", "timestamps"),
        ("unordered", "timestamps"),
        ("nonhourly", "timestamps"),
        ("before", "timestamps outside request"),
        ("after", "timestamps outside request"),
    ],
)
def test_hourly_timestamps(
    synthetic_pipeline_result,
    valid_request,
    field,
    failure,
    message,
):
    frame = getattr(synthetic_pipeline_result, field)
    first, second, last = frame.index[[0, 1, -1]]

    if failure == "dtype":
        frame["timestamp"] = frame["timestamp"].astype(str)
    elif failure == "timezone":
        frame["timestamp"] = frame["timestamp"].dt.tz_localize("UTC")
    elif failure == "missing":
        frame.loc[first, "timestamp"] = pd.NaT
    elif failure == "duplicate":
        frame.loc[second, "timestamp"] = frame.loc[first, "timestamp"]
    elif failure == "unordered":
        frame["timestamp"] = frame["timestamp"].iloc[::-1].to_numpy()
    elif failure == "nonhourly":
        frame.loc[first, "timestamp"] += pd.Timedelta(minutes=15)
    elif failure == "before":
        frame.loc[first, "timestamp"] -= pd.Timedelta(hours=1)
    elif failure == "after":
        frame.loc[last, "timestamp"] += pd.Timedelta(hours=1)

    with pytest.raises(RuntimeError, match=message):
        validate_pipeline_result(
            synthetic_pipeline_result, valid_request
        )


def test_hourly_index_mismatch(
    synthetic_pipeline_result, valid_request
):
    result = synthetic_pipeline_result
    result.anomaly_results.index = pd.RangeIndex(100, 124)

    with pytest.raises(RuntimeError, match="Forecast and anomaly index mismatch"):
        validate_pipeline_result(result, valid_request)


@pytest.mark.parametrize(
    "column",
    [
        "primaryspaceusage",
        "actual_kwh",
        "predicted_kwh",
        "residual_kwh",
        "absolute_residual_kwh",
        "actual_available",
    ],
)
def test_missing_anomaly_forecast_columns(
    synthetic_pipeline_result, valid_request, column
):
    result = synthetic_pipeline_result
    result.anomaly_results = result.anomaly_results.drop(columns=column)

    with pytest.raises(RuntimeError, match="Missing anomaly column"):
        validate_pipeline_result(result, valid_request)


@pytest.mark.parametrize(
    "column, value",
    [
        ("primaryspaceusage", "Other"),
        ("actual_kwh", 999.0),
        ("predicted_kwh", 999.0),
        ("residual_kwh", 999.0),
        ("absolute_residual_kwh", 999.0),
        ("actual_available", False),
    ],
)
def test_forecast_anomaly_mismatch(
    synthetic_pipeline_result, valid_request, column, value
):
    result = synthetic_pipeline_result
    result.anomaly_results.loc[
        result.anomaly_results.index[0], column
    ] = value

    with pytest.raises(RuntimeError, match="Forecast anomaly mismatch"):
        validate_pipeline_result(result, valid_request)


@pytest.mark.parametrize(
    "value, check",
    [
        (np.nan, "predictions_finite"),
        (np.inf, "predictions_finite"),
        (-np.inf, "predictions_finite"),
        (-1.0, "predictions_nonnegative"),
    ],
)
def test_invalid_predictions(
    synthetic_pipeline_result, valid_request, value, check
):
    result = synthetic_pipeline_result

    for frame in [result.forecast_results, result.anomaly_results]:
        frame.loc[frame.index[0], "predicted_kwh"] = value

    with pytest.raises(RuntimeError, match=check):
        validate_pipeline_result(result, valid_request)


@pytest.mark.parametrize("failure", ["dtype", "missing"])
def test_invalid_actual_flags(
    synthetic_pipeline_result, valid_request, failure
):
    result = synthetic_pipeline_result

    for frame in [result.forecast_results, result.anomaly_results]:
        if failure == "dtype":
            frame["actual_available"] = frame["actual_available"].astype(int)
        else:
            frame["actual_available"] = frame["actual_available"].astype("boolean")
            frame.loc[frame.index[0], "actual_available"] = pd.NA

    with pytest.raises(RuntimeError, match="Invalid actual availability flags"):
        validate_pipeline_result(result, valid_request)


@pytest.mark.parametrize("failure", ["dtype", "missing"])
def test_invalid_evaluation_flags(
    synthetic_pipeline_result, valid_request, failure
):
    frame = synthetic_pipeline_result.anomaly_results

    if failure == "dtype":
        frame["anomaly_evaluated"] = frame["anomaly_evaluated"].astype(int)
    else:
        frame["anomaly_evaluated"] = frame["anomaly_evaluated"].astype("boolean")
        frame.loc[frame.index[0], "anomaly_evaluated"] = pd.NA

    with pytest.raises(RuntimeError, match="Invalid anomaly evaluation flags"):
        validate_pipeline_result(
            synthetic_pipeline_result, valid_request
        )


@pytest.mark.parametrize(
    "field, path, value, check",
    [
        ("request_metadata", ("building_id",), "Wrong_ID",
         "request_building_match"),
        ("request_metadata", ("site_id",), "Wrong_ID",
         "request_site_match"),
        ("request_metadata", ("start_date",), "2017-11-01",
         "request_start_match"),
        ("request_metadata", ("end_date",), "2017-11-01",
         "request_end_match"),
        ("data_quality_summary", ("expected_hourly_records",), 999,
         "expected_record_count_match"),
        ("data_quality_summary", ("loaded_records",), 999,
         "loaded_record_count_match"),
        ("data_quality_summary", ("missing_hourly_records",), 999,
         "missing_record_accounting"),
        ("data_quality_summary", ("valid_actual_records",), 999,
         "actual_availability_match"),
        ("data_quality_summary", ("excluded_actual_records",), 999,
         "actual_exclusion_accounting"),
        ("execution_summary", ("forecast_records",), 999,
         "forecast_record_count_match"),
        ("execution_summary", ("anomaly_records",), 999,
         "anomaly_record_count_match"),
        ("execution_summary", ("anomaly_events",), 999,
         "event_record_count_match"),
        ("execution_summary", ("forecast_metrics", "unevaluated_records"), 999,
         "forecast_evaluation_accounting"),
        ("execution_summary", ("anomaly_summary", "coverage", "evaluated_records"), 999,
         "anomaly_evaluation_count_match"),
        ("execution_summary", ("anomaly_summary", "coverage", "unevaluated_records"), 999,
         "anomaly_evaluation_accounting"),
        ("execution_summary", ("anomaly_summary", "hourly_anomalies", "anomaly_candidate_records"), 999,
         "anomaly_candidate_count_match"),
        ("historical_risk_context", ("building", "building_id"), "Wrong_ID",
         "risk_building_match"),
        ("historical_risk_context", ("building", "site_id"), "Wrong_ID",
         "risk_site_match"),
        ("historical_risk_context", ("assessment", "scope"), "Live",
         "historical_risk_scope_preserved"),
        ("historical_risk_context", ("scores", "composite_risk_score"), 999,
         "historical_risk_score_match"),
        ("historical_risk_context", ("assessment", "inspection_priority"), "Low",
         "risk_priority_match"),
        ("historical_risk_context", ("methodology", "may_include_data_outside_requested_window"), False,
         "historical_temporal_limitation_preserved"),
        ("inspection_recommendations", ("building_id",), "Wrong_ID",
         "recommendation_identity_match"),
        ("inspection_recommendations", ("site_id",), "Wrong_ID",
         "recommendation_identity_match"),
        ("inspection_recommendations", ("recommendation_count",), 999,
         "recommendation_count_match"),
        ("model_metadata", ("registry_version",), "",
         "model_registry_version_available"),
        ("model_metadata", ("input_features",), 46,
         "model_feature_count_correct"),
        ("model_metadata", ("forecast_horizon_hours",), 2,
         "forecast_horizon_correct"),
        ("execution_summary", ("records_dropped",), 1,
         "no_hourly_records_dropped"),
        ("execution_summary", ("execution_status",), "Failed",
         "execution_completed"),
        ("execution_summary", ("completed_stages",), 7,
         "all_execution_stages_completed"),
        ("execution_summary", ("integrity", "records_preserved"), False,
         "execution_integrity_preserved"),
        ("execution_summary", ("methodology", "risk_score_recalculated"), True,
         "no_risk_recalculation"),
        ("execution_summary", ("methodology", "retraining_performed"), True,
         "no_retraining"),
        ("execution_summary", ("methodology", "live_data_enabled"), True,
         "no_live_data_claim"),
        ("execution_summary", ("methodology", "confirmed_fault_detection"), True,
         "no_confirmed_fault_claim"),
        ("execution_summary", ("methodology", "energy_savings_estimated"), True,
         "no_energy_savings_claim"),
    ],
)
def test_cross_stage_consistency(
    synthetic_pipeline_result,
    valid_request,
    field,
    path,
    value,
    check,
):
    target = getattr(synthetic_pipeline_result, field)

    for key in path[:-1]:
        target = target[key]

    target[path[-1]] = value

    with pytest.raises(RuntimeError, match=check):
        validate_pipeline_result(
            synthetic_pipeline_result, valid_request
        )


@pytest.mark.parametrize(
    "column, check",
    [
        ("actual_kwh", "unavailable_actual_values_masked"),
        ("residual_kwh", "unavailable_residuals_masked"),
        ("absolute_residual_kwh", "unavailable_residuals_masked"),
    ],
)
def test_unavailable_value_masking(
    synthetic_pipeline_result, valid_request, column, check
):
    result = synthetic_pipeline_result

    for frame in [result.forecast_results, result.anomaly_results]:
        index = frame.index[0]
        frame.loc[index, "actual_available"] = False

        for name in ["actual_kwh", "residual_kwh", "absolute_residual_kwh"]:
            frame.loc[index, name] = np.nan

        frame.loc[index, column] = 1.0

    with pytest.raises(RuntimeError, match=check):
        validate_pipeline_result(result, valid_request)


def test_anomaly_requires_actual(
    synthetic_pipeline_result, valid_request
):
    result = synthetic_pipeline_result

    for frame in [result.forecast_results, result.anomaly_results]:
        frame.loc[frame.index[0], "actual_available"] = False

    with pytest.raises(RuntimeError, match="anomaly_requires_valid_actual"):
        validate_pipeline_result(result, valid_request)


def test_candidate_requires_evaluation(
    synthetic_pipeline_result, valid_request
):
    result = synthetic_pipeline_result
    result.anomaly_results.loc[
        result.anomaly_results.index[0], "anomaly_evaluated"
    ] = False

    with pytest.raises(RuntimeError, match="candidate_requires_evaluation"):
        validate_pipeline_result(result, valid_request)


@pytest.mark.parametrize(
    "failure, check",
    [
        ("hours", "event_candidate_accounting"),
        ("building", "event_identity_match"),
        ("site", "event_identity_match"),
        ("start", "event_window_match"),
        ("end", "event_window_match"),
        ("reversed", "event_window_match"),
        ("duplicate", "event_ids_unique"),
    ],
)
def test_event_consistency(
    synthetic_pipeline_result, valid_request, failure, check
):
    events = synthetic_pipeline_result.anomaly_events
    index = events.index[0]

    if failure == "hours":
        events.loc[index, "anomaly_hours"] += 1
    elif failure == "building":
        events.loc[index, "building_id"] = "Wrong_ID"
    elif failure == "site":
        events.loc[index, "site_id"] = "Wrong_ID"
    elif failure == "start":
        events.loc[index, "event_start"] = pd.Timestamp("2017-09-30")
    elif failure == "end":
        events.loc[index, "event_end"] = pd.Timestamp("2017-10-02")
    elif failure == "reversed":
        events.loc[index, "event_end"] = (
            events.loc[index, "event_start"] - pd.Timedelta(hours=1)
        )
    elif failure == "duplicate":
        events["event_id"] = "Duplicate_ID"

    with pytest.raises(RuntimeError, match=check):
        validate_pipeline_result(
            synthetic_pipeline_result, valid_request
        )


def test_validation_determinism_and_nonmutation(
    synthetic_pipeline_result, valid_request
):
    result = synthetic_pipeline_result
    original = deepcopy(result)

    first = validate_pipeline_result(result, valid_request)
    second = validate_pipeline_result(result, valid_request)

    assert first == second

    for field in METADATA_FIELDS:
        assert getattr(result, field) == getattr(original, field)

    for field in DATAFRAME_FIELDS:
        pd.testing.assert_frame_equal(
            getattr(result, field), getattr(original, field)
        )
