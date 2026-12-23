"""Unit tests for anomaly event validation and aggregation."""

import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pipeline.anomaly_detection import generate_hourly_anomalies
from pipeline.anomaly_events import (
    EVENT_OUTPUT_SCHEMA,
    REQUIRED_EVENT_INPUT_COLUMNS,
    empty_event_output,
    validate_event_input,
    generate_anomaly_events,
)
from src.anomaly_detection import aggregate_anomaly_events


pytestmark = pytest.mark.unit


@pytest.fixture
def hourly_anomalies(
    mixed_anomaly_forecasts, synthetic_threshold_registry
):
    output, _ = generate_hourly_anomalies(
        mixed_anomaly_forecasts, synthetic_threshold_registry
    )
    return output


def test_empty_event_schema():
    events = empty_event_output()
    assert events.empty
    assert events.columns.tolist() == list(EVENT_OUTPUT_SCHEMA)
    assert events.dtypes.astype(str).to_dict() == EVENT_OUTPUT_SCHEMA


def test_event_window(hourly_anomalies, valid_request):
    start, end = validate_event_input(hourly_anomalies, valid_request)
    assert start == pd.Timestamp(valid_request.start_date)
    assert end == pd.Timestamp(valid_request.end_date) + pd.Timedelta(hours=23)


def test_invalid_request(hourly_anomalies):
    with pytest.raises(TypeError):
        generate_anomaly_events(hourly_anomalies, None)


@pytest.mark.parametrize("value", [None, [], {}, 123, "data"])
def test_invalid_event_input_type(value, valid_request):
    with pytest.raises(TypeError, match="Anomaly input"):
        generate_anomaly_events(value, valid_request)


def test_empty_event_input(hourly_anomalies, valid_request):
    with pytest.raises(ValueError, match="Anomaly input cannot be empty"):
        generate_anomaly_events(hourly_anomalies.iloc[:0], valid_request)


def test_duplicate_event_columns(hourly_anomalies, valid_request):
    data = pd.concat(
        [hourly_anomalies, hourly_anomalies[["severity"]]],
        axis=1,
    )
    with pytest.raises(ValueError, match="Duplicate anomaly input columns"):
        generate_anomaly_events(data, valid_request)


@pytest.mark.parametrize("column", REQUIRED_EVENT_INPUT_COLUMNS)
def test_missing_event_columns(hourly_anomalies, valid_request, column):
    with pytest.raises(ValueError, match="Missing event input columns"):
        generate_anomaly_events(
            hourly_anomalies.drop(columns=column),
            valid_request,
        )


@pytest.mark.parametrize(
    "failure, message",
    [
        ("dtype", "Event timestamps must be datetime"),
        ("missing", "Missing event timestamps"),
        ("timezone", "Event timestamps must be timezone-naive"),
        ("nonhourly", "Event timestamps must be hourly aligned"),
        ("duplicate", "Duplicate building timestamp records"),
        ("before", "Event timestamps outside request window"),
        ("after", "Event timestamps outside request window"),
    ],
)
def test_invalid_event_timestamps(
    hourly_anomalies, valid_request, failure, message
):
    data = hourly_anomalies.copy()

    if failure == "dtype":
        data["timestamp"] = data["timestamp"].astype(str)
    elif failure == "missing":
        data.loc[0, "timestamp"] = pd.NaT
    elif failure == "timezone":
        data["timestamp"] = data["timestamp"].dt.tz_localize("UTC")
    elif failure == "nonhourly":
        data.loc[0, "timestamp"] += pd.Timedelta(minutes=15)
    elif failure == "duplicate":
        data.loc[1, "timestamp"] = data.loc[0, "timestamp"]
    elif failure == "before":
        data.loc[0, "timestamp"] -= pd.Timedelta(hours=1)
    elif failure == "after":
        data.loc[23, "timestamp"] += pd.Timedelta(hours=1)

    with pytest.raises(ValueError, match=message):
        generate_anomaly_events(data, valid_request)


@pytest.mark.parametrize("column", ["building_id", "site_id"])
@pytest.mark.parametrize("value", ["Wrong_ID", None])
def test_event_identity_mismatch(
    hourly_anomalies, valid_request, column, value
):
    data = hourly_anomalies.copy()
    data.loc[0, column] = value

    with pytest.raises(ValueError, match="identity mismatch"):
        generate_anomaly_events(data, valid_request)


@pytest.mark.parametrize(
    "failure, message",
    [
        ("evaluation_dtype", "Invalid anomaly evaluation flags"),
        ("evaluation_missing", "Invalid anomaly evaluation flags"),
        ("candidate_dtype", "Invalid anomaly candidate flags"),
        ("severity", "Invalid evaluated severity values"),
        ("candidate_missing", "Missing evaluated anomaly flags"),
        ("unevaluated_classification", "Unevaluated records contain classifications"),
        ("candidate_mismatch", "Anomaly severity and candidate flags disagree"),
    ],
)
def test_invalid_event_classification(
    hourly_anomalies, valid_request, failure, message
):
    data = hourly_anomalies.copy()

    if failure == "evaluation_dtype":
        data["anomaly_evaluated"] = data["anomaly_evaluated"].astype(int)
    elif failure == "evaluation_missing":
        data["anomaly_evaluated"] = data["anomaly_evaluated"].astype("boolean")
        data.loc[0, "anomaly_evaluated"] = pd.NA
    elif failure == "candidate_dtype":
        data["is_anomaly"] = data["is_anomaly"].astype(str)
    elif failure == "severity":
        data.loc[0, "severity"] = "Unknown"
    elif failure == "candidate_missing":
        data.loc[0, "is_anomaly"] = pd.NA
    elif failure == "unevaluated_classification":
        data.loc[0, "anomaly_evaluated"] = False
    elif failure == "candidate_mismatch":
        data.loc[0, "is_anomaly"] = False

    with pytest.raises(ValueError, match=message):
        generate_anomaly_events(data, valid_request)


@pytest.mark.parametrize(
    "column",
    [
        "primaryspaceusage",
        "deviation_direction",
        "threshold_source",
        "calibration_confidence",
    ],
)
def test_missing_candidate_metadata(
    hourly_anomalies, valid_request, column
):
    data = hourly_anomalies.copy()
    data.loc[0, column] = None

    with pytest.raises(ValueError, match="Missing candidate metadata"):
        generate_anomaly_events(data, valid_request)


@pytest.mark.parametrize(
    "column, value, message",
    [
        ("severity_score", pd.NA, "Missing candidate severity scores"),
        ("severity_score", 0, "Invalid candidate severity scores"),
        ("critical_threshold_low_support", pd.NA, "Missing critical threshold support"),
        ("actual_kwh", np.inf, "Nonfinite candidate energy values"),
        ("predicted_kwh", np.nan, "Nonfinite candidate energy values"),
        ("actual_kwh", -1.0, "Negative candidate energy values"),
        ("predicted_kwh", -1.0, "Negative candidate energy values"),
        ("residual_kwh", 999.0, "Candidate residual values are inconsistent"),
        ("absolute_residual_kwh", 999.0, "Candidate absolute residuals are inconsistent"),
        ("deviation_direction", "Below Expected", "Candidate deviation directions are inconsistent"),
        ("threshold_ratio", np.inf, "Invalid candidate threshold ratios"),
        ("threshold_ratio", -1.0, "Invalid candidate threshold ratios"),
    ],
)
def test_invalid_candidate_values(
    hourly_anomalies, valid_request, column, value, message
):
    data = hourly_anomalies.copy()
    data.loc[0, column] = value

    with pytest.raises(ValueError, match=message):
        generate_anomaly_events(data, valid_request)


def test_mixed_event_accounting(hourly_anomalies, valid_request):
    events, summary = generate_anomaly_events(
        hourly_anomalies, valid_request
    )

    assert len(events) == 5
    assert summary["anomaly_candidate_records"] == 7
    assert summary["total_anomaly_hours"] == 7
    assert summary["single_hour_events"] == 3
    assert summary["multi_hour_events"] == 2
    assert summary["persistent_events"] == 0
    assert summary["maximum_event_duration_hours"] == 2
    assert summary["total_absolute_deviation_kwh"] == pytest.approx(63)
    assert summary["total_cumulative_residual_kwh"] == pytest.approx(9)
    assert summary["unaccounted_candidate_records"] == 0


def test_event_output_schema(hourly_anomalies, valid_request):
    events, _ = generate_anomaly_events(hourly_anomalies, valid_request)
    assert events.columns.tolist() == list(EVENT_OUTPUT_SCHEMA)
    assert events.dtypes.astype(str).to_dict() == EVENT_OUTPUT_SCHEMA
    assert events["event_id"].is_unique


def test_event_boundaries(hourly_anomalies, valid_request):
    events, summary = generate_anomaly_events(
        hourly_anomalies, valid_request
    )
    assert summary["request_start_boundary_events"] == 1
    assert summary["request_end_boundary_events"] == 1
    assert summary["potentially_truncated_events"] == 2

    assert events["potentially_truncated"].equals(
        events["touches_request_start"] | events["touches_request_end"]
    )


@pytest.mark.parametrize(
    "residuals, expected_events, expected_hours",
    [
        ([6, 6, 6], 1, 3),
        ([6, -6, 6], 3, 3),
        ([6, 0, 6], 2, 2),
        ([6, 3, 6], 2, 2),
        ([6, 12, 6], 1, 3),
        ([-6, -12, -6], 1, 3),
        ([2, 3, 5], 0, 0),
        ([6], 1, 1),
    ],
)
def test_event_grouping_rules(
    forecast_fixture_factory,
    synthetic_threshold_registry,
    valid_request,
    residuals,
    expected_events,
    expected_hours,
):
    values = np.zeros(24)
    values[:len(residuals)] = residuals

    hourly, _ = generate_hourly_anomalies(
        forecast_fixture_factory(values),
        synthetic_threshold_registry,
    )

    events, summary = generate_anomaly_events(hourly, valid_request)

    assert len(events) == expected_events
    assert summary["total_anomaly_hours"] == expected_hours


@pytest.mark.parametrize("duration", [1, 2, 23, 24])
def test_persistence_boundaries(
    forecast_fixture_factory,
    synthetic_threshold_registry,
    valid_request,
    duration,
):
    residuals = np.zeros(24)
    residuals[:duration] = 12

    hourly, _ = generate_hourly_anomalies(
        forecast_fixture_factory(residuals),
        synthetic_threshold_registry,
    )

    events, summary = generate_anomaly_events(hourly, valid_request)

    assert len(events) == 1
    assert events.iloc[0]["duration_hours"] == duration
    assert bool(events.iloc[0]["persistent_event_flag"]) == (duration >= 24)
    assert bool(events.iloc[0]["multi_hour_event_flag"]) == (duration > 1)
    assert summary["persistent_events"] == int(duration >= 24)


def test_missing_hour_breaks_event(
    persistent_anomaly_forecasts,
    synthetic_threshold_registry,
    valid_request,
):
    hourly, _ = generate_hourly_anomalies(
        persistent_anomaly_forecasts.drop(index=10),
        synthetic_threshold_registry,
    )

    events, summary = generate_anomaly_events(hourly, valid_request)

    assert len(events) == 2
    assert summary["total_anomaly_hours"] == 23
    assert summary["persistent_events"] == 0


def test_unavailable_actual_breaks_event(
    forecast_fixture_factory,
    synthetic_threshold_registry,
    valid_request,
):
    data = forecast_fixture_factory(
        np.full(24, 12.0),
        unavailable_indices=(10,),
    )

    hourly, _ = generate_hourly_anomalies(
        data, synthetic_threshold_registry
    )

    events, summary = generate_anomaly_events(hourly, valid_request)

    assert len(events) == 2
    assert summary["total_anomaly_hours"] == 23


def test_no_candidates_skip_aggregation(
    normal_forecasts,
    synthetic_threshold_registry,
    valid_request,
):
    hourly, _ = generate_hourly_anomalies(
        normal_forecasts, synthetic_threshold_registry
    )

    with patch(
        "pipeline.anomaly_events.aggregate_anomaly_events"
    ) as aggregator:
        events, summary = generate_anomaly_events(hourly, valid_request)
        aggregator.assert_not_called()

    assert events.empty
    assert summary["total_events"] == 0
    assert summary["maximum_event_duration_hours"] is None


def test_zero_threshold_event_ratios(
    mixed_anomaly_forecasts,
    zero_threshold_registry,
    valid_request,
):
    hourly, _ = generate_hourly_anomalies(
        mixed_anomaly_forecasts, zero_threshold_registry
    )

    events, _ = generate_anomaly_events(hourly, valid_request)

    assert events["max_threshold_ratio"].isna().all()
    assert events["mean_threshold_ratio"].isna().all()


@pytest.mark.parametrize(
    "failure, message",
    [
        ("empty", "Anomaly candidates produced no events"),
        ("duplicate", "Duplicate request-scoped event identifiers"),
        ("hours", "Anomaly hour accounting mismatch"),
        ("duration", "Event duration and anomaly hours disagree"),
        ("severity", "Event severity accounting mismatch"),
        ("actual", "Event energy accounting mismatch"),
        ("predicted", "Event energy accounting mismatch"),
        ("signed", "Event energy accounting mismatch"),
        ("absolute", "Event energy accounting mismatch"),
        ("ratio", "Infinite event threshold ratios"),
    ],
)
def test_corrupted_aggregation_output(
    hourly_anomalies, valid_request, failure, message
):
    def corrupted_aggregator(candidates):
        events = aggregate_anomaly_events(candidates).copy()
        index = events.index[0]

        if failure == "empty":
            return events.iloc[:0]
        elif failure == "duplicate":
            events["event_id"] = "Duplicate_ID"
        elif failure == "hours":
            events.loc[index, "anomaly_hours"] += 1
        elif failure == "duration":
            events.loc[index, "duration_hours"] += 1
        elif failure == "severity":
            events.loc[index, "high_hours"] += 1
        elif failure == "ratio":
            events.loc[index, "max_threshold_ratio"] = np.inf
        else:
            columns = {
                "actual": "total_actual_kwh",
                "predicted": "total_predicted_kwh",
                "signed": "cumulative_residual_kwh",
                "absolute": "cumulative_absolute_deviation_kwh",
            }
            events.loc[index, columns[failure]] += 100

        return events

    with patch(
        "pipeline.anomaly_events.aggregate_anomaly_events",
        side_effect=corrupted_aggregator,
    ):
        with pytest.raises(RuntimeError, match=message):
            generate_anomaly_events(hourly_anomalies, valid_request)


def test_event_energy_balance(hourly_anomalies, valid_request):
    events, _ = generate_anomaly_events(hourly_anomalies, valid_request)

    np.testing.assert_allclose(
        events["total_actual_kwh"] - events["total_predicted_kwh"],
        events["cumulative_residual_kwh"],
    )

    np.testing.assert_allclose(
        events["cumulative_absolute_deviation_kwh"]
        / events["anomaly_hours"],
        events["mean_absolute_deviation_kwh"],
    )


def test_event_nonmutation_and_determinism(
    hourly_anomalies, valid_request
):
    original = hourly_anomalies.copy(deep=True)

    first, first_summary = generate_anomaly_events(
        hourly_anomalies, valid_request
    )
    second, second_summary = generate_anomaly_events(
        hourly_anomalies, valid_request
    )

    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(hourly_anomalies, original)
    assert first_summary == second_summary
    assert json.loads(
        json.dumps(first_summary, allow_nan=False)
    ) == first_summary
