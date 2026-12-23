
"""Independent tests for historical monitoring metrics."""

import numpy as np
import pytest

from monitoring.metrics import (
    finite_values,
    numeric_drift,
    categorical_drift,
    performance_metrics,
    performance_alert,
)

from monitoring.run_monitoring import (
    quality_metrics,
    quality_alert,
    feature_group,
    sample_frame,
)

import pandas as pd

pytestmark = pytest.mark.unit


def test_finite_values():
    result = finite_values([1, 2, np.nan, np.inf, -np.inf])
    np.testing.assert_array_equal(result, [1, 2])


def test_numeric_identical_distributions():
    values = np.arange(1000)
    result = numeric_drift(values, values)
    assert result["psi"] == pytest.approx(0)
    assert result["ks_statistic"] == pytest.approx(0)
    assert result["status"] == "Normal"


def test_numeric_shift():
    result = numeric_drift(
        np.arange(1000),
        np.arange(1000) + 2000,
    )
    assert result["psi"] >= 0.25
    assert result["ks_statistic"] == pytest.approx(1)
    assert result["status"] == "Critical"


def test_numeric_constant_identical():
    result = numeric_drift(
        np.ones(200),
        np.ones(200),
    )
    assert result["psi"] == pytest.approx(0)
    assert result["status"] == "Normal"


def test_numeric_constant_shift():
    result = numeric_drift(
        np.ones(200),
        np.full(200, 2),
    )
    assert result["status"] == "Critical"


@pytest.mark.parametrize("count", [0, 1, 99])
def test_numeric_insufficient_data(count):
    result = numeric_drift(
        np.arange(200),
        np.arange(count),
    )
    assert result["status"] == "Insufficient Data"
    assert np.isnan(result["psi"])


def test_numeric_missing_values():
    result = numeric_drift(
        [1] * 200 + [np.nan, np.inf],
        [1] * 200 + [np.nan],
    )
    assert result["reference_count"] == 200
    assert result["current_count"] == 200
    assert result["status"] == "Normal"


def test_categorical_identical():
    values = ["A", "B"] * 100
    result = categorical_drift(values, values)
    assert result["js_divergence"] == pytest.approx(0)
    assert result["status"] == "Normal"


def test_categorical_disjoint():
    result = categorical_drift(
        ["A"] * 200,
        ["B"] * 200,
    )
    assert result["js_divergence"] == pytest.approx(1)
    assert result["status"] == "Critical"


def test_categorical_missing_values():
    result = categorical_drift(
        ["A"] * 200 + [None],
        ["A"] * 200 + [None],
    )
    assert result["reference_count"] == 200
    assert result["current_count"] == 200
    assert result["status"] == "Normal"


@pytest.mark.parametrize("count", [0, 1, 99])
def test_categorical_insufficient_data(count):
    result = categorical_drift(
        ["A"] * 200,
        ["B"] * count,
    )
    assert result["status"] == "Insufficient Data"


def test_known_performance_metrics():
    result = performance_metrics(
        [10, 20, 30],
        [8, 24, 30],
    )

    assert result["evaluated_records"] == 3
    assert result["mae"] == pytest.approx(2)
    assert result["rmse"] == pytest.approx(np.sqrt(20 / 3))
    assert result["bias"] == pytest.approx(-2 / 3)
    assert result["absolute_error_sum"] == 6
    assert result["squared_error_sum"] == 20


def test_perfect_predictions():
    result = performance_metrics(
        [0, 10, 20],
        [0, 10, 20],
    )
    assert result["mae"] == 0
    assert result["rmse"] == 0
    assert result["bias"] == 0


def test_invalid_predictions_excluded():
    result = performance_metrics(
        [10, np.nan, -1, 20, 30],
        [9, 10, 2, np.inf, -1],
    )
    assert result["records"] == 5
    assert result["evaluated_records"] == 1
    assert result["excluded_records"] == 4
    assert result["mae"] == 1


def test_empty_performance():
    result = performance_metrics([], [])
    assert result["evaluated_records"] == 0
    assert np.isnan(result["mae"])
    assert np.isnan(result["rmse"])
    assert np.isnan(result["bias"])


def test_performance_shape_mismatch():
    with pytest.raises(ValueError):
        performance_metrics([1, 2], [1])


@pytest.mark.parametrize(
    "reference,current,expected",
    [
        (10, 8, "Normal"),
        (10, 10, "Normal"),
        (10, 11, "Normal"),
        (10, 12.1, "Warning"),
        (10, 14.9, "Warning"),
        (10, 15, "Critical"),
        (10, 20, "Critical"),
    ],
)
def test_performance_alert_levels(reference, current, expected):
    change, status = performance_alert(
        reference, current, 1000
    )
    assert status == expected
    assert change == pytest.approx(
        100 * (current / reference - 1)
    )


@pytest.mark.parametrize(
    "reference,current,count",
    [
        (0, 1, 1000),
        (np.nan, 1, 1000),
        (1, np.nan, 1000),
        (1, 2, 99),
    ],
)
def test_performance_alert_insufficient(
    reference, current, count
):
    change, status = performance_alert(
        reference, current, count
    )
    assert status == "Insufficient Data"
    assert np.isnan(change)


def test_quality_record_accounting():
    df = pd.DataFrame({
        "electricity_kwh": [10, np.nan, -1, 20, 0],
        "electricity_imputed_flag": [
            False, False, False, True, False
        ],
        "missing_timestamp_flag": [
            False, True, False, False, False
        ],
    })

    result = quality_metrics(df)

    assert result["records"] == 5
    assert result["missing_target_records"] == 1
    assert result["invalid_target_records"] == 1
    assert result["imputed_target_records"] == 1
    assert result["missing_timestamp_records"] == 1
    assert result["excluded_records"] == 3
    assert result["valid_records"] == 2
    assert result["excluded_pct"] == pytest.approx(60)


@pytest.mark.parametrize(
    "current,expected",
    [
        (8, "Normal"),
        (14, "Normal"),
        (15, "Warning"),
        (19, "Warning"),
        (20, "Critical"),
        (30, "Critical"),
    ],
)
def test_quality_alert_levels(current, expected):
    reference = {
        "records": 1000,
        "excluded_pct": 10,
    }
    monitored = {
        "records": 1000,
        "excluded_pct": current,
    }

    change, status = quality_alert(reference, monitored)

    assert status == expected
    assert change == pytest.approx(current - 10)


def test_quality_alert_insufficient():
    reference = {"records": 1000, "excluded_pct": 10}
    current = {"records": 0, "excluded_pct": np.nan}

    change, status = quality_alert(reference, current)

    assert status == "Insufficient Data"
    assert np.isnan(change)


@pytest.mark.parametrize(
    "feature,expected",
    [
        ("month", "Calendar"),
        ("building_id", "Building Context"),
        ("sqm", "Building Context"),
        ("lag_24h", "Consumption History"),
        ("rolling_mean_24h", "Consumption History"),
        ("intensity_lag_1h", "Consumption History"),
        ("hour", "Temporal"),
    ],
)
def test_feature_group(feature, expected):
    assert feature_group(feature) == expected


def test_sampling_limit_and_reproducibility():
    df = pd.DataFrame({"value": np.arange(60000)})

    first = sample_frame(df)
    second = sample_frame(df)

    assert len(first) == 50000
    assert first.index.is_unique

    pd.testing.assert_frame_equal(first, second)


def test_small_sample_preserved():
    df = pd.DataFrame({"value": np.arange(100)})
    pd.testing.assert_frame_equal(sample_frame(df), df)
