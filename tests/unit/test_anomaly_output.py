"""Unit tests for anomaly summaries and cross-stage accounting."""

import json

import numpy as np
import pandas as pd
import pytest

from pipeline.anomaly_detection import generate_hourly_anomalies
from pipeline.anomaly_events import generate_anomaly_events
from pipeline.anomaly_output import (
    build_anomaly_summary,
    generate_anomaly_output,
)


pytestmark = pytest.mark.unit


@pytest.fixture
def summary_inputs(
    mixed_anomaly_forecasts,
    synthetic_threshold_registry,
    valid_request,
):
    hourly, hourly_summary = generate_hourly_anomalies(
        mixed_anomaly_forecasts, synthetic_threshold_registry
    )

    events, event_summary = generate_anomaly_events(
        hourly, valid_request
    )

    return hourly, events, hourly_summary, event_summary


@pytest.mark.parametrize(
    "forecast_fixture, threshold_fixture, evaluated, candidates, events, status",
    [
        (
            "normal_forecasts", "synthetic_threshold_registry",
            24, 0, 0, "Evaluated",
        ),
        (
            "mixed_anomaly_forecasts", "synthetic_threshold_registry",
            24, 7, 5, "Evaluated",
        ),
        (
            "persistent_anomaly_forecasts", "synthetic_threshold_registry",
            24, 24, 1, "Evaluated",
        ),
        (
            "partially_unavailable_forecasts", "synthetic_threshold_registry",
            21, 21, 2, "Partially Evaluated",
        ),
        (
            "unavailable_actual_forecasts", "synthetic_threshold_registry",
            0, 0, 0, "Not Evaluated",
        ),
        (
            "normal_forecasts", "missing_threshold_registry",
            0, 0, 0, "Not Evaluated",
        ),
    ],
)
def test_complete_anomaly_stage(
    request,
    valid_request,
    forecast_fixture,
    threshold_fixture,
    evaluated,
    candidates,
    events,
    status,
):
    forecasts = request.getfixturevalue(forecast_fixture)
    thresholds = request.getfixturevalue(threshold_fixture)

    hourly, event_output, summary = generate_anomaly_output(
        forecasts, thresholds, valid_request
    )

    assert len(hourly) == 24
    assert len(event_output) == events
    assert summary["assessment_status"] == status

    coverage = summary["coverage"]
    assert coverage["expected_hourly_records"] == 24
    assert coverage["loaded_hourly_records"] == 24
    assert coverage["evaluated_records"] == evaluated
    assert coverage["unevaluated_records"] == 24 - evaluated
    assert coverage["evaluation_coverage_pct"] == pytest.approx(
        evaluated / 24 * 100
    )

    assert summary["hourly_anomalies"]["anomaly_candidate_records"] == candidates
    assert summary["events"]["total_anomaly_hours"] == candidates
    assert summary["integrity"]["unaccounted_candidate_records"] == 0

    assert json.loads(
        json.dumps(summary, allow_nan=False)
    ) == summary


def test_known_anomaly_summary(summary_inputs, valid_request):
    summary = build_anomaly_summary(*summary_inputs, valid_request)

    hourly = summary["hourly_anomalies"]

    assert hourly["severity_distribution"] == {
        "Normal": 16,
        "Warning": 1,
        "High": 4,
        "Critical": 3,
    }

    assert hourly["anomaly_rate_pct"] == pytest.approx(7 / 24 * 100)
    assert hourly["critical_rate_pct"] == pytest.approx(3 / 24 * 100)
    assert hourly["above_expected_records"] == 4
    assert hourly["below_expected_records"] == 3
    assert hourly["total_signed_deviation_kwh"] == pytest.approx(9)
    assert hourly["total_absolute_deviation_kwh"] == pytest.approx(63)

    assert sum(hourly["severity_distribution_pct"].values()) == (
        pytest.approx(100)
    )


def test_no_evidence_is_not_normal(
    unavailable_actual_forecasts,
    synthetic_threshold_registry,
    valid_request,
):
    _, _, summary = generate_anomaly_output(
        unavailable_actual_forecasts,
        synthetic_threshold_registry,
        valid_request,
    )

    hourly = summary["hourly_anomalies"]

    assert summary["assessment_status"] == "Not Evaluated"
    assert hourly["anomaly_rate_pct"] is None
    assert hourly["critical_rate_pct"] is None
    assert hourly["total_signed_deviation_kwh"] is None
    assert hourly["total_absolute_deviation_kwh"] is None
    assert sum(hourly["severity_distribution"].values()) == 0
    assert all(
        value is None
        for value in hourly["severity_distribution_pct"].values()
    )


def test_incomplete_hourly_coverage(
    normal_forecasts,
    synthetic_threshold_registry,
    valid_request,
):
    data = normal_forecasts.drop(index=[5, 12])

    _, _, summary = generate_anomaly_output(
        data, synthetic_threshold_registry, valid_request
    )

    coverage = summary["coverage"]

    assert summary["assessment_status"] == "Partially Evaluated"
    assert coverage["missing_hourly_records"] == 2
    assert coverage["record_coverage_pct"] == pytest.approx(22 / 24 * 100)
    assert coverage["evaluation_coverage_pct"] == pytest.approx(22 / 24 * 100)
    assert coverage["evaluation_eligibility_pct"] == 100


def test_status_precedence_in_summary(
    partially_unavailable_forecasts,
    missing_threshold_registry,
    valid_request,
):
    _, _, summary = generate_anomaly_output(
        partially_unavailable_forecasts,
        missing_threshold_registry,
        valid_request,
    )

    coverage = summary["coverage"]
    assert coverage["actual_unavailable_records"] == 3
    assert coverage["threshold_unavailable_records"] == 21
    assert coverage["unevaluated_records"] == 24
    assert coverage["threshold_coverage_pct"] == 0


def test_threshold_quality_and_limitations(
    mixed_anomaly_forecasts,
    zero_threshold_registry,
    valid_request,
):
    registry = zero_threshold_registry.copy()
    registry["critical_threshold_low_support"] = True

    _, _, summary = generate_anomaly_output(
        mixed_anomaly_forecasts, registry, valid_request
    )

    quality = summary["threshold_quality"]

    assert quality["low_support_critical_threshold_records"] == 24
    assert quality["undefined_threshold_ratio_records"] == 24
    assert quality["critical_threshold_support_limited"] is True
    assert quality["threshold_recalibration_performed"] is False

    limitations = " ".join(summary["limitations"]).lower()
    assert "limited statistical tail support" in limitations
    assert "threshold ratios are undefined" in limitations


def test_methodological_scope(summary_inputs, valid_request):
    summary = build_anomaly_summary(*summary_inputs, valid_request)
    methodology = summary["methodology"]

    assert methodology["anomaly_candidate_levels"] == ["High", "Critical"]
    assert methodology["anomaly_rate_denominator"] == "Evaluated Hourly Records"
    assert methodology["evaluation_coverage_denominator"] == "Expected Hourly Records"
    assert methodology["threshold_coverage_denominator"] == "Loaded Hourly Records"

    for key in [
        "full_event_history_guaranteed",
        "confirmed_fault_detection",
        "energy_savings_estimated",
        "risk_score_recalculated",
        "live_data_enabled",
        "retraining_performed",
    ]:
        assert methodology[key] is False


@pytest.mark.parametrize("position", [0, 1])
@pytest.mark.parametrize("value", [None, [], {}, 123])
def test_invalid_summary_dataframe(
    summary_inputs, valid_request, position, value
):
    inputs = list(summary_inputs)
    inputs[position] = value

    with pytest.raises(TypeError):
        build_anomaly_summary(*inputs, valid_request)


def test_empty_hourly_summary_input(summary_inputs, valid_request):
    hourly, events, hs, es = summary_inputs

    with pytest.raises(ValueError, match="Hourly anomaly output cannot be empty"):
        build_anomaly_summary(hourly.iloc[:0], events, hs, es, valid_request)


def test_invalid_event_schema(summary_inputs, valid_request):
    hourly, events, hs, es = summary_inputs

    with pytest.raises(ValueError, match="Unexpected anomaly event output schema"):
        build_anomaly_summary(
            hourly, events.drop(columns="event_id"), hs, es, valid_request
        )


def test_excess_hourly_records(summary_inputs, valid_request):
    hourly, events, hs, es = summary_inputs
    hourly = pd.concat([hourly, hourly.iloc[[0]]], ignore_index=True)

    with pytest.raises(RuntimeError, match="Hourly records exceed expected"):
        build_anomaly_summary(hourly, events, hs, es, valid_request)


@pytest.mark.parametrize(
    "stage, key, message",
    [
        ("hourly", "forecast_records", "Hourly record accounting mismatch"),
        ("hourly", "evaluated_records", "Evaluated record accounting mismatch"),
        ("hourly", "unevaluated_records", "Unevaluated record accounting mismatch"),
        ("hourly", "anomaly_candidate_records", "Hourly candidate accounting mismatch"),
        ("event", "anomaly_candidate_records", "Event candidate accounting mismatch"),
        ("event", "total_events", "Event count accounting mismatch"),
        ("event", "unaccounted_candidate_records", "Unaccounted anomaly candidates"),
    ],
)
def test_cross_stage_summary_mismatch(
    summary_inputs, valid_request, stage, key, message
):
    hourly, events, hs, es = summary_inputs
    hs = hs.copy()
    es = es.copy()

    target = hs if stage == "hourly" else es
    target[key] += 1

    with pytest.raises(RuntimeError, match=message):
        build_anomaly_summary(hourly, events, hs, es, valid_request)


@pytest.mark.parametrize(
    "failure, message",
    [
        ("severity", "Severity distribution accounting mismatch"),
        ("candidate_severity", "Candidate severity accounting mismatch"),
        ("status", "Evaluation status accounting mismatch"),
        ("unevaluated_status", "Unevaluated status accounting mismatch"),
        ("direction", "Candidate direction accounting mismatch"),
        ("hours", "Event anomaly hour accounting mismatch"),
        ("absolute", "Absolute deviation accounting mismatch"),
        ("signed", "Signed deviation accounting mismatch"),
        ("ratio", "Infinite hourly threshold ratios"),
    ],
)
def test_summary_integrity_failures(
    summary_inputs, valid_request, failure, message
):
    hourly, events, hs, es = summary_inputs
    hourly = hourly.copy(deep=True)
    events = events.copy(deep=True)
    index = events.index[0]

    if failure == "severity":
        hourly.loc[0, "severity"] = "Unknown"
    elif failure == "candidate_severity":
        hourly.loc[0, "severity"] = "Normal"
    elif failure == "status":
        hourly.loc[0, "anomaly_evaluation_status"] = None
    elif failure == "unevaluated_status":
        hourly.loc[0, "anomaly_evaluation_status"] = "Actual Unavailable"
    elif failure == "direction":
        hourly.loc[0, "deviation_direction"] = "Unknown"
    elif failure == "hours":
        events.loc[index, "anomaly_hours"] += 1
    elif failure == "absolute":
        events.loc[index, "cumulative_absolute_deviation_kwh"] += 100
    elif failure == "signed":
        events.loc[index, "cumulative_residual_kwh"] += 100
    elif failure == "ratio":
        hourly.loc[0, "threshold_ratio"] = np.inf

    with pytest.raises(RuntimeError, match=message):
        build_anomaly_summary(hourly, events, hs, es, valid_request)


def test_invalid_request(summary_inputs):
    with pytest.raises(TypeError):
        build_anomaly_summary(*summary_inputs, None)


def test_invalid_request_complete_stage(
    normal_forecasts, synthetic_threshold_registry
):
    with pytest.raises(TypeError):
        generate_anomaly_output(
            normal_forecasts, synthetic_threshold_registry, None
        )


def test_summary_determinism_and_nonmutation(
    summary_inputs, valid_request
):
    hourly, events, hs, es = summary_inputs

    original_hourly = hourly.copy(deep=True)
    original_events = events.copy(deep=True)
    original_hs = hs.copy()
    original_es = es.copy()

    first = build_anomaly_summary(*summary_inputs, valid_request)
    second = build_anomaly_summary(*summary_inputs, valid_request)

    assert first == second
    pd.testing.assert_frame_equal(hourly, original_hourly)
    pd.testing.assert_frame_equal(events, original_events)
    assert hs == original_hs
    assert es == original_es
