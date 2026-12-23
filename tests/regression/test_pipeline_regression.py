"""Regression tests for established engineering behavior."""

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from pipeline.serialization import serialize_pipeline_result

from tests.integration.test_pipeline_integration import pipeline_environment


pytestmark = pytest.mark.regression


def test_known_energy_accounting_regression(
    pipeline_environment, valid_request
):
    env = pipeline_environment

    residuals = np.zeros(24)

    residuals[0] = 6
    residuals[1] = 12
    residuals[3] = 7
    residuals[4] = -8
    residuals[8] = -12
    residuals[9] = -7
    residuals[12] = 3
    residuals[23] = 11

    data = env["data"].copy(deep=True)
    data["electricity_kwh"] = 20.0 + residuals

    env["data_loader"].side_effect = None
    env["data_loader"].return_value = data

    env["model"].model.predict.side_effect = None
    env["model"].model.predict.return_value = np.full(24, 20.0)

    result = env["engine"].run(valid_request)

    summary = result.execution_summary["anomaly_summary"]

    assert summary["hourly_anomalies"]["severity_distribution"] == {
        "Normal": 16,
        "Warning": 1,
        "High": 4,
        "Critical": 3,
    }

    assert summary["hourly_anomalies"]["anomaly_candidate_records"] == 7
    assert summary["hourly_anomalies"]["total_absolute_deviation_kwh"] == 63
    assert summary["hourly_anomalies"]["total_signed_deviation_kwh"] == 9

    assert len(result.anomaly_events) == 5

    assert result.anomaly_events["duration_hours"].tolist() == [2, 1, 1, 2, 1]

    assert summary["events"]["potentially_truncated_events"] == 2

    metrics = result.execution_summary["forecast_metrics"]

    assert metrics["mae_kwh"] == pytest.approx(
        np.abs(residuals).mean()
    )

    assert metrics["rmse_kwh"] == pytest.approx(
        np.sqrt(np.mean(residuals ** 2))
    )


def test_threshold_boundary_regression(
    pipeline_environment, valid_request
):
    env = pipeline_environment

    residuals = np.zeros(24)
    residuals[:8] = [2, 2.1, 5, 5.1, 10, 10.1, -5, -10]

    data = env["data"].copy(deep=True)
    data["electricity_kwh"] = 20 + residuals

    env["data_loader"].side_effect = None
    env["data_loader"].return_value = data

    env["model"].model.predict.side_effect = None
    env["model"].model.predict.return_value = np.full(24, 20.0)

    result = env["engine"].run(valid_request)

    assert result.anomaly_results["severity"].iloc[:8].tolist() == [
        "Normal", "Warning", "Warning", "High",
        "High", "Critical", "Warning", "High",
    ]


def test_historical_risk_window_regression(
    pipeline_environment, valid_request
):
    env = pipeline_environment

    first = env["engine"].run(valid_request)

    new_request = replace(
        valid_request,
        start_date=date(2017, 11, 1),
        end_date=date(2017, 11, 1),
    )

    data = env["data"].copy(deep=True)
    data["timestamp"] = pd.date_range(
        "2017-11-01", periods=24, freq="h"
    )

    env["data_loader"].side_effect = None
    env["data_loader"].return_value = data

    second = env["engine"].run(new_request)

    for key in [
        "scores", "ranking", "assessment",
        "historical_indicators", "risk_drivers",
    ]:
        assert first.historical_risk_context[key] == (
            second.historical_risk_context[key]
        )

    assert first.historical_risk_context["requested_window"] != (
        second.historical_risk_context["requested_window"]
    )

    assert first.inspection_recommendations == (
        second.inspection_recommendations
    )


def test_no_unsupported_operational_claims(
    pipeline_environment, valid_request
):
    result = pipeline_environment["engine"].run(valid_request)

    methodology = result.execution_summary["methodology"]

    for key in [
        "live_data_enabled",
        "retraining_performed",
        "risk_score_recalculated",
        "confirmed_fault_detection",
        "energy_savings_estimated",
        "production_deployed",
    ]:
        assert methodology[key] is False


def test_serialized_missing_values_regression(
    pipeline_environment, valid_request
):
    env = pipeline_environment

    data = env["data"].copy(deep=True)
    data.loc[0, "electricity_kwh"] = np.nan

    env["data_loader"].side_effect = None
    env["data_loader"].return_value = data

    result = env["engine"].run(valid_request)
    payload = serialize_pipeline_result(result, valid_request)

    forecast = payload["forecast_results"]["records"][0]
    anomaly = payload["anomaly_results"]["records"][0]

    assert forecast["actual_kwh"] is None
    assert forecast["residual_kwh"] is None
    assert forecast["absolute_residual_kwh"] is None
    assert forecast["actual_available"] is False

    assert anomaly["anomaly_evaluated"] is False
    assert anomaly["severity"] is None
    assert anomaly["is_anomaly"] is None
    assert anomaly["severity_score"] is None


def test_no_risk_recalculation_from_anomaly_changes(
    pipeline_environment, valid_request
):
    env = pipeline_environment

    first = env["engine"].run(valid_request)

    data = env["data"].copy(deep=True)
    data["electricity_kwh"] = 1000.0

    env["data_loader"].side_effect = None
    env["data_loader"].return_value = data

    second = env["engine"].run(valid_request)

    assert first.historical_risk_context == second.historical_risk_context

    assert first.inspection_recommendations == (
        second.inspection_recommendations
    )

    assert second.execution_summary["anomaly_summary"][
        "hourly_anomalies"
    ]["anomaly_candidate_records"] == 24
