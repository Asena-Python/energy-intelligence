"""Unit tests for threshold validation and hourly anomalies."""

import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pipeline.config import (
    FORECAST_OUTPUT_COLUMNS,
    THRESHOLD_REGISTRY_PATH,
)
from pipeline.anomaly_detection import (
    initialize_threshold_registry,
    generate_hourly_anomalies,
    THRESHOLD_COLUMNS,
    THRESHOLD_METADATA_COLUMNS,
)
from src.anomaly_detection import detect_anomalies


pytestmark = pytest.mark.unit


def test_threshold_initialization(synthetic_threshold_registry):
    with patch(
        "pipeline.anomaly_detection.load_threshold_registry",
        return_value=synthetic_threshold_registry,
    ) as loader:
        result = initialize_threshold_registry()
        loader.assert_called_once_with(THRESHOLD_REGISTRY_PATH)
        assert result is synthetic_threshold_registry


def test_threshold_initialization_failure():
    with patch(
        "pipeline.anomaly_detection.load_threshold_registry",
        side_effect=FileNotFoundError("Registry unavailable"),
    ):
        with pytest.raises(FileNotFoundError):
            initialize_threshold_registry()


@pytest.mark.parametrize("value", [None, [], {}, 123, "data"])
def test_invalid_forecast_type(value, synthetic_threshold_registry):
    with pytest.raises(TypeError, match="Forecast input"):
        generate_hourly_anomalies(
            value, synthetic_threshold_registry
        )


def test_empty_forecasts(
    normal_forecasts, synthetic_threshold_registry
):
    with pytest.raises(ValueError, match="Forecast input is empty"):
        generate_hourly_anomalies(
            normal_forecasts.iloc[:0],
            synthetic_threshold_registry,
        )


def test_duplicate_forecast_columns(
    normal_forecasts, synthetic_threshold_registry
):
    data = pd.concat(
        [normal_forecasts, normal_forecasts[["actual_kwh"]]],
        axis=1,
    )
    with pytest.raises(ValueError, match="Duplicate forecast columns"):
        generate_hourly_anomalies(data, synthetic_threshold_registry)


@pytest.mark.parametrize("column", FORECAST_OUTPUT_COLUMNS)
def test_missing_forecast_columns(
    normal_forecasts, synthetic_threshold_registry, column
):
    with pytest.raises(ValueError, match="Missing forecast columns"):
        generate_hourly_anomalies(
            normal_forecasts.drop(columns=column),
            synthetic_threshold_registry,
        )


def test_duplicate_forecast_records(
    normal_forecasts, synthetic_threshold_registry
):
    data = pd.concat(
        [normal_forecasts, normal_forecasts.iloc[[0]]],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="Duplicate forecast records"):
        generate_hourly_anomalies(data, synthetic_threshold_registry)


@pytest.mark.parametrize("dtype", ["int64", "object", "string"])
def test_invalid_availability_dtype(
    normal_forecasts, synthetic_threshold_registry, dtype
):
    data = normal_forecasts.copy()
    data["actual_available"] = data["actual_available"].astype(dtype)
    with pytest.raises(TypeError, match="Invalid actual availability"):
        generate_hourly_anomalies(data, synthetic_threshold_registry)


def test_missing_availability_flag(
    normal_forecasts, synthetic_threshold_registry
):
    data = normal_forecasts.copy()
    data["actual_available"] = data["actual_available"].astype("boolean")
    data.loc[0, "actual_available"] = pd.NA
    with pytest.raises(ValueError, match="Missing actual availability"):
        generate_hourly_anomalies(data, synthetic_threshold_registry)


@pytest.mark.parametrize("value", [None, [], {}, 123, "registry"])
def test_invalid_registry_type(normal_forecasts, value):
    with pytest.raises(TypeError, match="Threshold registry"):
        generate_hourly_anomalies(normal_forecasts, value)


@pytest.mark.parametrize(
    "column",
    [
        "building_id",
        "site_id",
        *THRESHOLD_COLUMNS,
        *THRESHOLD_METADATA_COLUMNS,
    ],
)
def test_missing_threshold_columns(
    normal_forecasts, synthetic_threshold_registry, column
):
    registry = synthetic_threshold_registry.drop(columns=column)
    with pytest.raises(ValueError, match="Incomplete threshold registry"):
        generate_hourly_anomalies(normal_forecasts, registry)


def test_duplicate_threshold_columns(
    normal_forecasts, synthetic_threshold_registry
):
    registry = pd.concat(
        [
            synthetic_threshold_registry,
            synthetic_threshold_registry[["high_threshold_kwh"]],
        ],
        axis=1,
    )
    with pytest.raises(ValueError, match="Duplicate threshold columns"):
        generate_hourly_anomalies(normal_forecasts, registry)


@pytest.mark.parametrize(
    "failure",
    ["duplicate", "missing"],
)
def test_invalid_threshold_building_ids(
    normal_forecasts, synthetic_threshold_registry, failure
):
    registry = synthetic_threshold_registry.copy()
    if failure == "duplicate":
        registry = pd.concat([registry, registry], ignore_index=True)
    else:
        registry.loc[0, "building_id"] = None

    with pytest.raises(ValueError, match="Invalid threshold building IDs"):
        generate_hourly_anomalies(normal_forecasts, registry)


@pytest.mark.parametrize("column", THRESHOLD_COLUMNS)
@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf, -np.inf])
def test_invalid_threshold_values(
    normal_forecasts, synthetic_threshold_registry, column, value
):
    registry = synthetic_threshold_registry.copy()
    registry.loc[0, column] = value

    with pytest.raises(ValueError, match="Invalid threshold values"):
        generate_hourly_anomalies(normal_forecasts, registry)


@pytest.mark.parametrize(
    "values",
    [(6, 5, 10), (2, 11, 10), (10, 5, 2)],
)
def test_invalid_threshold_order(
    normal_forecasts, synthetic_threshold_registry, values
):
    registry = synthetic_threshold_registry.copy()
    for column, value in zip(THRESHOLD_COLUMNS, values):
        registry[column] = float(value)

    with pytest.raises(ValueError, match="Invalid threshold ordering"):
        generate_hourly_anomalies(normal_forecasts, registry)


def test_threshold_site_mismatch(
    normal_forecasts, synthetic_threshold_registry
):
    registry = synthetic_threshold_registry.copy()
    registry["site_id"] = "Wrong_Site"

    with pytest.raises(ValueError, match="Threshold site identity mismatch"):
        generate_hourly_anomalies(normal_forecasts, registry)


@pytest.mark.parametrize(
    "residual, severity, score, candidate, direction",
    [
        (0, "Normal", 0, False, "No Deviation"),
        (1, "Normal", 0, False, "Above Expected"),
        (2, "Normal", 0, False, "Above Expected"),
        (2.1, "Warning", 1, False, "Above Expected"),
        (5, "Warning", 1, False, "Above Expected"),
        (5.1, "High", 2, True, "Above Expected"),
        (10, "High", 2, True, "Above Expected"),
        (10.1, "Critical", 3, True, "Above Expected"),
        (-2, "Normal", 0, False, "Below Expected"),
        (-2.1, "Warning", 1, False, "Below Expected"),
        (-5, "Warning", 1, False, "Below Expected"),
        (-5.1, "High", 2, True, "Below Expected"),
        (-10, "High", 2, True, "Below Expected"),
        (-10.1, "Critical", 3, True, "Below Expected"),
    ],
)
def test_severity_boundaries(
    forecast_fixture_factory,
    synthetic_threshold_registry,
    residual, severity, score, candidate, direction,
):
    residuals = np.zeros(24)
    residuals[0] = residual

    data = forecast_fixture_factory(residuals)
    output, _ = generate_hourly_anomalies(
        data, synthetic_threshold_registry
    )

    row = output.iloc[0]
    assert row["severity"] == severity
    assert row["severity_score"] == score
    assert bool(row["is_anomaly"]) == candidate
    assert row["deviation_direction"] == direction
    assert row["threshold_ratio"] == pytest.approx(abs(residual) / 5)


def test_normal_operation(
    normal_forecasts, synthetic_threshold_registry
):
    output, summary = generate_hourly_anomalies(
        normal_forecasts, synthetic_threshold_registry
    )
    assert output["severity"].eq("Normal").all()
    assert summary["normal_records"] == 24
    assert summary["anomaly_candidate_records"] == 0
    assert summary["anomaly_rate_pct"] == 0


def test_mixed_anomaly_accounting(
    mixed_anomaly_forecasts, synthetic_threshold_registry
):
    _, summary = generate_hourly_anomalies(
        mixed_anomaly_forecasts, synthetic_threshold_registry
    )
    assert summary["normal_records"] == 16
    assert summary["warning_records"] == 1
    assert summary["high_records"] == 4
    assert summary["critical_records"] == 3
    assert summary["anomaly_candidate_records"] == 7
    assert summary["anomaly_rate_pct"] == pytest.approx(7 / 24 * 100)


@pytest.mark.parametrize(
    "fixture_name, evaluated",
    [
        ("partially_unavailable_forecasts", 21),
        ("unavailable_actual_forecasts", 0),
    ],
)
def test_unavailable_actuals(
    request, synthetic_threshold_registry, fixture_name, evaluated
):
    data = request.getfixturevalue(fixture_name)
    output, summary = generate_hourly_anomalies(
        data, synthetic_threshold_registry
    )
    unavailable = ~output["anomaly_evaluated"]

    assert summary["evaluated_records"] == evaluated
    assert summary["unevaluated_records"] == 24 - evaluated
    assert output.loc[
        unavailable, "anomaly_evaluation_status"
    ].eq("Actual Unavailable").all()

    for column in [
        "severity", "is_anomaly", "severity_score",
        "deviation_direction", "threshold_ratio",
    ]:
        assert output.loc[unavailable, column].isna().all()


def test_missing_building_threshold(
    normal_forecasts, missing_threshold_registry
):
    output, summary = generate_hourly_anomalies(
        normal_forecasts, missing_threshold_registry
    )
    assert not output["threshold_available"].any()
    assert not output["anomaly_evaluated"].any()
    assert output["severity"].isna().all()
    assert summary["anomaly_rate_pct"] is None
    assert summary["eligible_actual_without_threshold"] == 24


def test_empty_threshold_registry(
    normal_forecasts, synthetic_threshold_registry
):
    output, summary = generate_hourly_anomalies(
        normal_forecasts,
        synthetic_threshold_registry.iloc[:0],
    )
    assert summary["evaluated_records"] == 0
    assert output["severity"].isna().all()


def test_actual_unavailable_status_precedence(
    unavailable_actual_forecasts, missing_threshold_registry
):
    output, summary = generate_hourly_anomalies(
        unavailable_actual_forecasts,
        missing_threshold_registry,
    )
    assert output["anomaly_evaluation_status"].eq(
        "Actual Unavailable"
    ).all()
    assert summary["actual_unavailable_records"] == 24
    assert summary["threshold_unavailable_records"] == 24
    assert summary["eligible_actual_without_threshold"] == 0


def test_zero_high_threshold(
    mixed_anomaly_forecasts, zero_threshold_registry
):
    output, summary = generate_hourly_anomalies(
        mixed_anomaly_forecasts, zero_threshold_registry
    )
    assert output["anomaly_evaluated"].all()
    assert output["threshold_ratio"].isna().all()
    assert summary["undefined_threshold_ratio_records"] == 24


def test_low_support_metadata(
    normal_forecasts, synthetic_threshold_registry
):
    registry = synthetic_threshold_registry.copy()
    registry["critical_threshold_low_support"] = True

    output, summary = generate_hourly_anomalies(
        normal_forecasts, registry
    )
    assert output["critical_threshold_low_support"].all()
    assert summary["low_support_critical_threshold_records"] == 24


@pytest.mark.parametrize(
    "column, value",
    [
        ("residual_kwh", np.nan),
        ("residual_kwh", np.inf),
        ("absolute_residual_kwh", np.inf),
        ("absolute_residual_kwh", -1.0),
        ("absolute_residual_kwh", 999.0),
    ],
)
def test_invalid_residual_values(
    normal_forecasts, synthetic_threshold_registry, column, value
):
    data = normal_forecasts.copy()
    data.loc[0, column] = value

    with pytest.raises(ValueError, match="Invalid eligible residual values"):
        generate_hourly_anomalies(data, synthetic_threshold_registry)


@pytest.mark.parametrize(
    "failure, message",
    [
        ("count", "Anomaly record count changed"),
        ("building_order", "Anomaly record order changed"),
        ("timestamp_order", "Anomaly record order changed"),
        ("severity", "Unexpected anomaly classification"),
        ("candidate", "Anomaly candidate classification mismatch"),
    ],
)
def test_invalid_detector_output(
    normal_forecasts, synthetic_threshold_registry, failure, message
):
    def corrupted_detector(data, registry):
        result = detect_anomalies(data, registry).copy()

        if failure == "count":
            result = result.iloc[:-1]
        elif failure == "building_order":
            result["building_id"] = "Wrong_Building"
        elif failure == "timestamp_order":
            result = result.iloc[::-1]
        elif failure == "severity":
            result["severity"] = "Unknown"
        elif failure == "candidate":
            result["is_anomaly"] = True

        return result

    with patch(
        "pipeline.anomaly_detection.detect_anomalies",
        side_effect=corrupted_detector,
    ):
        with pytest.raises(RuntimeError, match=message):
            generate_hourly_anomalies(
                normal_forecasts, synthetic_threshold_registry
            )


def test_infinite_ratio_rejected(
    mixed_anomaly_forecasts, synthetic_threshold_registry
):
    def corrupted_detector(data, registry):
        result = detect_anomalies(data, registry).copy()
        result["high_threshold_kwh"] = 1e-320
        return result

    with patch(
        "pipeline.anomaly_detection.detect_anomalies",
        side_effect=corrupted_detector,
    ):
        with np.errstate(over="ignore"):
            with pytest.raises(RuntimeError, match="Infinite threshold ratios"):
                generate_hourly_anomalies(
                    mixed_anomaly_forecasts,
                    synthetic_threshold_registry,
                )


def test_detector_not_called_without_eligible_records(
    unavailable_actual_forecasts, synthetic_threshold_registry
):
    with patch(
        "pipeline.anomaly_detection.detect_anomalies"
    ) as detector:
        generate_hourly_anomalies(
            unavailable_actual_forecasts,
            synthetic_threshold_registry,
        )
        detector.assert_not_called()


def test_record_order_and_index_preserved(
    mixed_anomaly_forecasts, synthetic_threshold_registry
):
    data = mixed_anomaly_forecasts.copy()
    data.index = pd.RangeIndex(100, 124)

    output, _ = generate_hourly_anomalies(
        data, synthetic_threshold_registry
    )
    pd.testing.assert_frame_equal(
        output[list(FORECAST_OUTPUT_COLUMNS)], data
    )


def test_hourly_input_nonmutation_and_determinism(
    mixed_anomaly_forecasts, synthetic_threshold_registry
):
    original = mixed_anomaly_forecasts.copy(deep=True)
    registry = synthetic_threshold_registry.copy(deep=True)

    first, first_summary = generate_hourly_anomalies(
        mixed_anomaly_forecasts, synthetic_threshold_registry
    )
    second, second_summary = generate_hourly_anomalies(
        mixed_anomaly_forecasts, synthetic_threshold_registry
    )

    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(mixed_anomaly_forecasts, original)
    pd.testing.assert_frame_equal(synthetic_threshold_registry, registry)
    assert first_summary == second_summary
    assert json.loads(
        json.dumps(first_summary, allow_nan=False)
    ) == first_summary
