"""Unit tests for eligible-record forecast metrics."""

import json

import numpy as np
import pandas as pd
import pytest

from pipeline.data_quality import assess_data_quality
from pipeline.forecast_output import (
    build_forecast_output,
    calculate_forecast_metrics,
)


pytestmark = pytest.mark.unit


@pytest.fixture
def metric_output_factory(
    clean_historical_data,
    valid_request,
):
    def create(actuals, predictions, available=None):

        data = clean_historical_data.iloc[
            :len(actuals)
        ].copy()

        data["electricity_kwh"] = np.asarray(
            actuals,
            dtype="float64",
        )

        data, _ = assess_data_quality(
            data,
            valid_request,
        )

        if available is not None:
            data["actual_available"] = np.asarray(
                available,
                dtype=bool,
            )

        return build_forecast_output(
            data,
            predictions,
        )

    return create


def test_known_metric_values(metric_output_factory):
    output = metric_output_factory(
        [10, 20, 30, 40],
        [8, 22, 30, 36],
    )

    summary = calculate_forecast_metrics(output)

    assert summary["forecast_records"] == 4
    assert summary["evaluated_records"] == 4
    assert summary["unevaluated_records"] == 0
    assert summary["evaluation_coverage_pct"] == 100

    assert summary["total_predicted_kwh"] == 96
    assert summary["evaluated_predicted_kwh"] == 96
    assert summary["evaluated_actual_kwh"] == 100

    assert summary["mae_kwh"] == 2
    assert summary["rmse_kwh"] == pytest.approx(np.sqrt(6))
    assert summary["mean_residual_kwh"] == 1
    assert summary["total_residual_kwh"] == 4
    assert summary["total_absolute_residual_kwh"] == 8

    assert summary["above_expected_records"] == 2
    assert summary["below_expected_records"] == 1
    assert summary["exact_match_records"] == 1
    assert summary["evaluation_available"] is True


def test_metrics_exclude_unavailable_actuals(
    metric_output_factory,
):
    output = metric_output_factory(
        [10, 20, 30, 40],
        [8, 22, 30, 36],
        [True, False, True, False],
    )

    summary = calculate_forecast_metrics(output)

    assert summary["forecast_records"] == 4
    assert summary["evaluated_records"] == 2
    assert summary["unevaluated_records"] == 2
    assert summary["evaluation_coverage_pct"] == 50

    assert summary["total_predicted_kwh"] == 96
    assert summary["evaluated_predicted_kwh"] == 38
    assert summary["evaluated_actual_kwh"] == 40

    assert summary["mae_kwh"] == 1
    assert summary["rmse_kwh"] == pytest.approx(np.sqrt(2))
    assert summary["total_residual_kwh"] == 2
    assert summary["total_absolute_residual_kwh"] == 2


@pytest.mark.parametrize(
    "actuals, predictions, expected_mae, expected_rmse",
    [
        ([10, 20], [10, 20], 0, 0),
        ([10, 20], [8, 18], 2, 2),
        ([10, 20], [12, 22], 2, 2),
        ([10, 20], [8, 22], 2, 2),
        ([0, 0], [0, 0], 0, 0),
        ([0, 0], [2, 4], 3, np.sqrt(10)),
        ([10], [7], 3, 3),
        ([10], [13], 3, 3),
        ([10], [10], 0, 0),
    ],
)
def test_error_metrics(
    metric_output_factory,
    actuals,
    predictions,
    expected_mae,
    expected_rmse,
):
    output = metric_output_factory(
        actuals,
        predictions,
    )

    summary = calculate_forecast_metrics(output)

    assert summary["mae_kwh"] == pytest.approx(
        expected_mae
    )

    assert summary["rmse_kwh"] == pytest.approx(
        expected_rmse
    )


@pytest.mark.parametrize(
    "actuals, predictions, above, below, exact",
    [
        ([10, 20], [8, 18], 2, 0, 0),
        ([10, 20], [12, 22], 0, 2, 0),
        ([10, 20], [10, 20], 0, 0, 2),
        ([10, 20, 30], [8, 22, 30], 1, 1, 1),
    ],
)
def test_residual_direction_counts(
    metric_output_factory,
    actuals,
    predictions,
    above,
    below,
    exact,
):
    summary = calculate_forecast_metrics(
        metric_output_factory(actuals, predictions)
    )

    assert summary["above_expected_records"] == above
    assert summary["below_expected_records"] == below
    assert summary["exact_match_records"] == exact


def test_no_eligible_actuals(metric_output_factory):
    output = metric_output_factory(
        [np.nan, np.nan],
        [10, 20],
    )

    summary = calculate_forecast_metrics(output)

    assert summary["forecast_records"] == 2
    assert summary["evaluated_records"] == 0
    assert summary["unevaluated_records"] == 2
    assert summary["evaluation_coverage_pct"] == 0
    assert summary["total_predicted_kwh"] == 30
    assert summary["evaluation_available"] is False

    for key in [
        "evaluated_predicted_kwh",
        "evaluated_actual_kwh",
        "mae_kwh",
        "rmse_kwh",
        "mean_residual_kwh",
        "total_residual_kwh",
        "total_absolute_residual_kwh",
    ]:
        assert summary[key] is None

    assert summary["above_expected_records"] == 0
    assert summary["below_expected_records"] == 0
    assert summary["exact_match_records"] == 0


def test_empty_output_metrics(metric_output_factory):
    output = metric_output_factory(
        [10],
        [10],
    ).iloc[:0]

    summary = calculate_forecast_metrics(output)

    assert summary["forecast_records"] == 0
    assert summary["evaluated_records"] == 0
    assert summary["unevaluated_records"] == 0
    assert summary["evaluation_coverage_pct"] == 0
    assert summary["total_predicted_kwh"] == 0
    assert summary["evaluation_available"] is False
    assert summary["mae_kwh"] is None
    assert summary["rmse_kwh"] is None


@pytest.mark.parametrize(
    "fixture_name, expected_evaluated",
    [
        ("clean_historical_data", 24),
        ("mixed_quality_data", 18),
        ("missing_actual_data", 0),
        ("incomplete_hourly_data", 22),
        ("zero_consumption_data", 24),
    ],
)
def test_metric_accounting(
    request,
    valid_request,
    fixture_name,
    expected_evaluated,
):
    data, _ = assess_data_quality(
        request.getfixturevalue(fixture_name),
        valid_request,
    )

    output = build_forecast_output(
        data,
        np.full(len(data), 20.0),
    )

    summary = calculate_forecast_metrics(output)

    assert summary["forecast_records"] == len(data)
    assert summary["evaluated_records"] == expected_evaluated

    assert (
        summary["evaluated_records"]
        + summary["unevaluated_records"]
        == len(data)
    )

    assert (
        summary["above_expected_records"]
        + summary["below_expected_records"]
        + summary["exact_match_records"]
        == expected_evaluated
    )

    assert summary["evaluation_coverage_pct"] == (
        pytest.approx(expected_evaluated / len(data) * 100)
    )


def test_residual_energy_balance(metric_output_factory):
    output = metric_output_factory(
        [10, 20, 30, 40],
        [8, 22, 30, 36],
    )

    summary = calculate_forecast_metrics(output)

    assert summary["total_residual_kwh"] == pytest.approx(
        summary["evaluated_actual_kwh"]
        - summary["evaluated_predicted_kwh"]
    )


def test_mae_rmse_relationship(metric_output_factory):
    output = metric_output_factory(
        [10, 20, 30, 40],
        [8, 22, 30, 36],
    )

    summary = calculate_forecast_metrics(output)

    assert summary["rmse_kwh"] >= summary["mae_kwh"] >= 0

    assert summary["total_absolute_residual_kwh"] == (
        pytest.approx(
            summary["mae_kwh"]
            * summary["evaluated_records"]
        )
    )


@pytest.mark.parametrize(
    "actuals, predictions",
    [
        ([10, 20], [8, 22]),
        ([np.nan, np.nan], [8, 22]),
        ([10, np.nan], [8, 22]),
        ([0, 0], [0, 0]),
    ],
)
def test_metrics_strict_json(
    metric_output_factory,
    actuals,
    predictions,
):
    output = metric_output_factory(
        actuals,
        predictions,
    )

    summary = calculate_forecast_metrics(output)

    assert json.loads(
        json.dumps(summary, allow_nan=False)
    ) == summary


def test_metrics_do_not_mutate_output(metric_output_factory):
    output = metric_output_factory(
        [10, 20],
        [8, 22],
    )

    original = output.copy(deep=True)

    calculate_forecast_metrics(output)

    pd.testing.assert_frame_equal(output, original)


def test_metrics_deterministic(metric_output_factory):
    output = metric_output_factory(
        [10, 20],
        [8, 22],
    )

    assert calculate_forecast_metrics(output) == (
        calculate_forecast_metrics(output)
    )
