"""Validate deterministic anomaly detection fixtures."""

import numpy as np
import pandas as pd
import pytest

from pipeline.anomaly_detection import (
    generate_hourly_anomalies,
)

from pipeline.anomaly_events import (
    EVENT_OUTPUT_SCHEMA,
)

from pipeline.anomaly_output import (
    generate_anomaly_output,
)


pytestmark = pytest.mark.unit


def test_threshold_registry_identity(
    synthetic_threshold_registry,
    valid_request,
):

    row = synthetic_threshold_registry.iloc[0]

    assert row["building_id"] == valid_request.building_id
    assert row["site_id"] == valid_request.site_id


def test_threshold_order(synthetic_threshold_registry):

    row = synthetic_threshold_registry.iloc[0]

    assert (
        row["warning_threshold_kwh"]
        < row["high_threshold_kwh"]
        < row["critical_threshold_kwh"]
    )


def test_normal_forecast_fixture(normal_forecasts):

    assert len(normal_forecasts) == 24

    assert normal_forecasts["residual_kwh"].eq(0).all()

    assert normal_forecasts["actual_available"].all()


def test_normal_anomaly_output(
    normal_forecasts,
    synthetic_threshold_registry,
    valid_request,
):

    anomalies, events, summary = generate_anomaly_output(
        normal_forecasts,
        synthetic_threshold_registry,
        valid_request,
    )

    assert anomalies["severity"].eq("Normal").all()

    assert events.empty

    assert list(events.columns) == list(EVENT_OUTPUT_SCHEMA)

    assert summary["assessment_status"] == "Evaluated"

    assert summary["hourly_anomalies"]["anomaly_rate_pct"] == 0


@pytest.mark.parametrize(
    "index, expected_severity",
    [
        (0, "Normal"),
        (1, "Normal"),
        (2, "Normal"),
        (3, "Warning"),
        (4, "Warning"),
        (5, "High"),
        (6, "High"),
        (7, "Critical"),
        (8, "Normal"),
        (9, "Warning"),
        (10, "Warning"),
        (11, "High"),
        (12, "High"),
        (13, "Critical"),
    ],
)
def test_severity_boundaries(
    severity_boundary_forecasts,
    synthetic_threshold_registry,
    index,
    expected_severity,
):

    anomalies, _ = generate_hourly_anomalies(
        severity_boundary_forecasts,
        synthetic_threshold_registry,
    )

    assert anomalies.loc[index, "severity"] == (
        expected_severity
    )


def test_mixed_anomaly_candidate_count(
    mixed_anomaly_forecasts,
    synthetic_threshold_registry,
):

    anomalies, _ = generate_hourly_anomalies(
        mixed_anomaly_forecasts,
        synthetic_threshold_registry,
    )

    assert anomalies["is_anomaly"].sum() == 7

    assert anomalies["severity"].eq("High").sum() == 4

    assert anomalies["severity"].eq("Critical").sum() == 3

    assert anomalies["severity"].eq("Warning").sum() == 1


def test_mixed_event_count(
    mixed_anomaly_forecasts,
    synthetic_threshold_registry,
    valid_request,
):

    _, events, summary = generate_anomaly_output(
        mixed_anomaly_forecasts,
        synthetic_threshold_registry,
        valid_request,
    )

    assert len(events) == 5

    assert events["anomaly_hours"].sum() == 7

    assert summary["events"]["total_events"] == 5


def test_mixed_event_durations(
    mixed_anomaly_forecasts,
    synthetic_threshold_registry,
    valid_request,
):

    _, events, _ = generate_anomaly_output(
        mixed_anomaly_forecasts,
        synthetic_threshold_registry,
        valid_request,
    )

    assert events["duration_hours"].tolist() == [
        2, 1, 1, 2, 1
    ]


def test_direction_change_splits_events(
    mixed_anomaly_forecasts,
    synthetic_threshold_registry,
    valid_request,
):

    _, events, _ = generate_anomaly_output(
        mixed_anomaly_forecasts,
        synthetic_threshold_registry,
        valid_request,
    )

    assert events["deviation_direction"].tolist() == [
        "Above Expected",
        "Above Expected",
        "Below Expected",
        "Below Expected",
        "Above Expected",
    ]


def test_request_boundary_events(
    mixed_anomaly_forecasts,
    synthetic_threshold_registry,
    valid_request,
):

    _, events, summary = generate_anomaly_output(
        mixed_anomaly_forecasts,
        synthetic_threshold_registry,
        valid_request,
    )

    assert events["touches_request_start"].sum() == 1

    assert events["touches_request_end"].sum() == 1

    assert events["potentially_truncated"].sum() == 2

    assert summary["events"]["potentially_truncated_events"] == 2


def test_event_energy_accounting(
    mixed_anomaly_forecasts,
    synthetic_threshold_registry,
    valid_request,
):

    _, events, summary = generate_anomaly_output(
        mixed_anomaly_forecasts,
        synthetic_threshold_registry,
        valid_request,
    )

    assert events[
        "cumulative_absolute_deviation_kwh"
    ].sum() == pytest.approx(63.0)

    assert events[
        "cumulative_residual_kwh"
    ].sum() == pytest.approx(9.0)

    assert summary["hourly_anomalies"][
        "total_absolute_deviation_kwh"
    ] == pytest.approx(63.0)


def test_persistent_anomaly_fixture(
    persistent_anomaly_forecasts,
    synthetic_threshold_registry,
    valid_request,
):

    anomalies, events, summary = generate_anomaly_output(
        persistent_anomaly_forecasts,
        synthetic_threshold_registry,
        valid_request,
    )

    assert anomalies["severity"].eq("Critical").all()

    assert len(events) == 1

    assert events.iloc[0]["duration_hours"] == 24

    assert bool(events.iloc[0]["persistent_event_flag"])

    assert summary["events"]["persistent_events"] == 1

    assert summary["hourly_anomalies"]["anomaly_rate_pct"] == 100


def test_partially_unavailable_actuals(
    partially_unavailable_forecasts,
    synthetic_threshold_registry,
    valid_request,
):

    anomalies, events, summary = generate_anomaly_output(
        partially_unavailable_forecasts,
        synthetic_threshold_registry,
        valid_request,
    )

    assert len(anomalies) == 24

    assert anomalies["anomaly_evaluated"].sum() == 21

    assert anomalies["severity"].isna().sum() == 3

    assert events["anomaly_hours"].sum() == 21

    assert summary["assessment_status"] == "Partially Evaluated"

    assert summary["coverage"]["actual_unavailable_records"] == 3


def test_all_actuals_unavailable(
    unavailable_actual_forecasts,
    synthetic_threshold_registry,
    valid_request,
):

    anomalies, events, summary = generate_anomaly_output(
        unavailable_actual_forecasts,
        synthetic_threshold_registry,
        valid_request,
    )

    assert not anomalies["anomaly_evaluated"].any()

    assert anomalies["severity"].isna().all()

    assert events.empty

    assert summary["assessment_status"] == "Not Evaluated"

    assert summary["hourly_anomalies"]["anomaly_rate_pct"] is None


def test_missing_threshold_fixture(
    normal_forecasts,
    missing_threshold_registry,
    valid_request,
):

    anomalies, events, summary = generate_anomaly_output(
        normal_forecasts,
        missing_threshold_registry,
        valid_request,
    )

    assert not anomalies["threshold_available"].any()

    assert not anomalies["anomaly_evaluated"].any()

    assert events.empty

    assert summary["coverage"]["threshold_unavailable_records"] == 24


def test_zero_threshold_ratio(
    severity_boundary_forecasts,
    zero_threshold_registry,
):

    anomalies, _ = generate_hourly_anomalies(
        severity_boundary_forecasts,
        zero_threshold_registry,
    )

    assert anomalies["anomaly_evaluated"].all()

    assert anomalies["threshold_ratio"].isna().all()


@pytest.mark.parametrize(
    "failure_type",
    [
        "negative",
        "infinite",
        "missing",
        "invalid_order",
        "duplicate",
        "wrong_site",
    ],
)
def test_invalid_threshold_fixture(
    normal_forecasts,
    invalid_threshold_registry,
    failure_type,
):

    registry = invalid_threshold_registry(failure_type)

    with pytest.raises((ValueError, RuntimeError)):

        generate_hourly_anomalies(
            normal_forecasts,
            registry,
        )


def test_threshold_fixture_isolation(
    synthetic_threshold_registry,
    zero_threshold_registry,
    missing_threshold_registry,
):

    assert synthetic_threshold_registry.iloc[0][
        "high_threshold_kwh"
    ] == 5.0

    assert zero_threshold_registry.iloc[0][
        "high_threshold_kwh"
    ] == 0.0

    assert synthetic_threshold_registry.iloc[0][
        "building_id"
    ] != missing_threshold_registry.iloc[0]["building_id"]


def test_anomaly_input_not_mutated(
    mixed_anomaly_forecasts,
    synthetic_threshold_registry,
    valid_request,
):

    original_forecasts = mixed_anomaly_forecasts.copy(deep=True)

    original_thresholds = synthetic_threshold_registry.copy(
        deep=True
    )

    generate_anomaly_output(
        mixed_anomaly_forecasts,
        synthetic_threshold_registry,
        valid_request,
    )

    pd.testing.assert_frame_equal(
        mixed_anomaly_forecasts,
        original_forecasts,
    )

    pd.testing.assert_frame_equal(
        synthetic_threshold_registry,
        original_thresholds,
    )
