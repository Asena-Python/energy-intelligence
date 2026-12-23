"""Independent validation of structured pipeline results."""

from dataclasses import fields
import json

import numpy as np
import pandas as pd

from pipeline.contracts import (
    PipelineResult,
)

from pipeline.config import (
    FORECAST_OUTPUT_COLUMNS,
    RISK_ASSESSMENT_SCOPE,
)

from pipeline.input_validation import validate_request


RESULT_VALIDATION_VERSION = "1.0.0"

METADATA_FIELDS = (
    "request_metadata",
    "model_metadata",
    "data_quality_summary",
    "historical_risk_context",
    "inspection_recommendations",
    "execution_summary",
)

DATAFRAME_FIELDS = (
    "forecast_results",
    "anomaly_results",
    "anomaly_events",
)

EXPECTED_RESULT_FIELDS = (
    "request_metadata",
    "model_metadata",
    "data_quality_summary",
    "forecast_results",
    "anomaly_results",
    "anomaly_events",
    "historical_risk_context",
    "inspection_recommendations",
    "execution_summary",
)


def validate_pipeline_result(result, request):
    """Validate result structure and cross-stage consistency."""

    validate_request(request)

    if not isinstance(result, PipelineResult):

        raise TypeError(
            "Result must be a PipelineResult."
        )

    actual_fields = tuple(
        field.name for field in fields(result)
    )

    if actual_fields != EXPECTED_RESULT_FIELDS:

        raise RuntimeError(
            "Unexpected pipeline result contract."
        )

    for name in METADATA_FIELDS:

        value = getattr(result, name)

        if not isinstance(value, dict):

            raise TypeError(
                f"{name} must be a dictionary."
            )

        json.dumps(value, allow_nan=False)

    for name in DATAFRAME_FIELDS:

        frame = getattr(result, name)

        if not isinstance(frame, pd.DataFrame):

            raise TypeError(
                f"{name} must be a DataFrame."
            )

        if not frame.columns.is_unique:

            raise RuntimeError(
                f"Duplicate columns in {name}."
            )

    metadata = result.request_metadata
    model = result.model_metadata
    quality = result.data_quality_summary
    execution = result.execution_summary

    forecasts = result.forecast_results
    anomalies = result.anomaly_results
    events = result.anomaly_events

    risk = result.historical_risk_context

    recommendations = (
        result.inspection_recommendations
    )

    forecast_metrics = execution["forecast_metrics"]

    anomaly_summary = execution["anomaly_summary"]

    risk_summary = execution["risk_summary"]

    expected_records = (
        (request.end_date - request.start_date).days + 1
    ) * 24

    window_start = pd.Timestamp(request.start_date)

    window_end = (
        pd.Timestamp(request.end_date)
        + pd.Timedelta(days=1)
    )

    if forecasts.empty or anomalies.empty:

        raise RuntimeError(
            "Hourly pipeline outputs cannot be empty."
        )

    if tuple(forecasts.columns) != FORECAST_OUTPUT_COLUMNS:

        raise RuntimeError(
            "Unexpected forecast output schema."
        )

    for name, frame in [
        ("forecast", forecasts),
        ("anomaly", anomalies),
    ]:

        if not frame["building_id"].eq(
            request.building_id
        ).fillna(False).all():

            raise RuntimeError(
                f"Incorrect {name} building identity."
            )

        if not frame["site_id"].eq(
            request.site_id
        ).fillna(False).all():

            raise RuntimeError(
                f"Incorrect {name} site identity."
            )

        timestamps = frame["timestamp"]

        if not pd.api.types.is_datetime64_any_dtype(
            timestamps
        ):

            raise RuntimeError(
                f"Invalid {name} timestamp type."
            )

        if (
            timestamps.dt.tz is not None
            or timestamps.isna().any()
            or not timestamps.is_unique
            or not timestamps.is_monotonic_increasing
            or not timestamps.eq(
                timestamps.dt.floor("h")
            ).all()
        ):

            raise RuntimeError(
                f"Invalid {name} timestamps."
            )

        if not (
            timestamps.ge(window_start)
            & timestamps.lt(window_end)
        ).all():

            raise RuntimeError(
                f"{name} timestamps outside request."
            )

    if not forecasts.index.equals(anomalies.index):

        raise RuntimeError(
            "Forecast and anomaly index mismatch."
        )

    for column in FORECAST_OUTPUT_COLUMNS:

        if column not in anomalies.columns:

            raise RuntimeError(
                f"Missing anomaly column: {column}"
            )

        try:

            pd.testing.assert_series_equal(
                forecasts[column],
                anomalies[column],
                check_dtype=False,
                check_exact=True,
            )

        except AssertionError as error:

            raise RuntimeError(
                f"Forecast anomaly mismatch: {column}"
            ) from error

    predictions = forecasts[
        "predicted_kwh"
    ].to_numpy(dtype=float)

    actual_available = forecasts["actual_available"]

    if (
        not pd.api.types.is_bool_dtype(actual_available)
        or actual_available.isna().any()
    ):

        raise RuntimeError(
            "Invalid actual availability flags."
        )

    actual_count = int(actual_available.sum())

    evaluated = anomalies["anomaly_evaluated"]

    if (
        not pd.api.types.is_bool_dtype(evaluated)
        or evaluated.isna().any()
    ):

        raise RuntimeError(
            "Invalid anomaly evaluation flags."
        )

    evaluated_count = int(evaluated.sum())

    candidate_mask = anomalies[
        "is_anomaly"
    ].fillna(False).astype(bool)

    candidate_count = int(candidate_mask.sum())

    event_hours = int(events["anomaly_hours"].sum())

    event_identity_valid = (
        events["building_id"].eq(
            request.building_id
        ).fillna(False).all()
        and events["site_id"].eq(
            request.site_id
        ).fillna(False).all()
    )

    event_window_valid = (
        events["event_start"].ge(window_start).all()
        and events["event_end"].lt(window_end).all()
        and events["event_start"].le(
            events["event_end"]
        ).all()
    )

    checks = {
        "request_building_match":
            metadata["building_id"]
            == request.building_id,

        "request_site_match":
            metadata["site_id"] == request.site_id,

        "request_start_match":
            metadata["start_date"]
            == request.start_date.isoformat(),

        "request_end_match":
            metadata["end_date"]
            == request.end_date.isoformat(),

        "expected_record_count_match":
            quality["expected_hourly_records"]
            == expected_records,

        "loaded_record_count_match":
            quality["loaded_records"]
            == execution["loaded_records"]
            == len(forecasts)
            == len(anomalies),

        "missing_record_accounting":
            quality["missing_hourly_records"]
            + len(forecasts)
            == expected_records,

        "forecast_record_count_match":
            execution["forecast_records"]
            == len(forecasts),

        "anomaly_record_count_match":
            execution["anomaly_records"]
            == len(anomalies),

        "event_record_count_match":
            execution["anomaly_events"]
            == len(events)
            == anomaly_summary["events"]["total_events"],

        "predictions_finite":
            bool(np.isfinite(predictions).all()),

        "predictions_nonnegative":
            bool((predictions >= 0).all()),

        "actual_availability_match":
            actual_count
            == quality["valid_actual_records"]
            == forecast_metrics["evaluated_records"],

        "actual_exclusion_accounting":
            len(forecasts) - actual_count
            == quality["excluded_actual_records"],

        "unavailable_actual_values_masked":
            forecasts.loc[
                ~actual_available,
                "actual_kwh",
            ].isna().all(),

        "unavailable_residuals_masked":
            forecasts.loc[
                ~actual_available,
                [
                    "residual_kwh",
                    "absolute_residual_kwh",
                ],
            ].isna().all().all(),

        "forecast_evaluation_accounting":
            forecast_metrics["evaluated_records"]
            + forecast_metrics["unevaluated_records"]
            == len(forecasts),

        "anomaly_evaluation_count_match":
            evaluated_count
            == anomaly_summary["coverage"][
                "evaluated_records"
            ],

        "anomaly_evaluation_accounting":
            evaluated_count
            + anomaly_summary["coverage"][
                "unevaluated_records"
            ]
            == len(anomalies),

        "anomaly_requires_valid_actual":
            not (evaluated & ~actual_available).any(),

        "candidate_requires_evaluation":
            not (candidate_mask & ~evaluated).any(),

        "anomaly_candidate_count_match":
            candidate_count
            == anomaly_summary["hourly_anomalies"][
                "anomaly_candidate_records"
            ],

        "event_candidate_accounting":
            event_hours == candidate_count,

        "event_identity_match":
            event_identity_valid,

        "event_window_match":
            event_window_valid,

        "event_ids_unique":
            events["event_id"].is_unique,

        "risk_building_match":
            risk["building"]["building_id"]
            == risk_summary["building"]["building_id"]
            == request.building_id,

        "risk_site_match":
            risk["building"]["site_id"]
            == risk_summary["building"]["site_id"]
            == request.site_id,

        "historical_risk_scope_preserved":
            risk["assessment"]["scope"]
            == risk_summary["assessment_scope"]
            == RISK_ASSESSMENT_SCOPE,

        "historical_risk_score_match":
            risk["scores"]["composite_risk_score"]
            == risk_summary["composite_risk_score"],

        "risk_priority_match":
            risk["assessment"]["inspection_priority"]
            == risk_summary["inspection_priority"]
            == recommendations["inspection_priority"],

        "recommendation_identity_match":
            recommendations["building_id"]
            == request.building_id
            and recommendations["site_id"]
            == request.site_id,

        "recommendation_count_match":
            len(recommendations["recommended_actions"])
            == recommendations["recommendation_count"]
            == risk_summary["recommendation_count"],

        "historical_temporal_limitation_preserved":
            risk["methodology"][
                "may_include_data_outside_requested_window"
            ] is True,

        "model_registry_version_available":
            bool(model["registry_version"]),

        "model_feature_count_correct":
            model["input_features"] == 47,

        "forecast_horizon_correct":
            model["forecast_horizon_hours"] == 1,

        "no_hourly_records_dropped":
            execution["records_dropped"] == 0,

        "execution_completed":
            execution["execution_status"]
            == "Completed",

        "all_execution_stages_completed":
            execution["completed_stages"] == 8,

        "execution_integrity_preserved":
            all(
                value is True
                for value in execution["integrity"].values()
            ),

        "no_risk_recalculation":
            execution["methodology"][
                "risk_score_recalculated"
            ] is False,

        "no_retraining":
            execution["methodology"][
                "retraining_performed"
            ] is False,

        "no_live_data_claim":
            execution["methodology"][
                "live_data_enabled"
            ] is False,

        "no_confirmed_fault_claim":
            execution["methodology"][
                "confirmed_fault_detection"
            ] is False,

        "no_energy_savings_claim":
            execution["methodology"][
                "energy_savings_estimated"
            ] is False,
    }

    checks = {
        name: bool(passed)
        for name, passed in checks.items()
    }

    failed = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    if failed:

        raise RuntimeError(
            f"Pipeline result validation failed: {failed}"
        )

    return {
        "validation_version":
            RESULT_VALIDATION_VERSION,

        "validation_passed": True,

        "total_checks": len(checks),

        "passed_checks": sum(checks.values()),

        "failed_checks": 0,

        "result_contract_fields":
            len(actual_fields),

        "metadata_fields":
            len(METADATA_FIELDS),

        "dataframe_fields":
            len(DATAFRAME_FIELDS),

        "forecast_records": len(forecasts),

        "anomaly_records": len(anomalies),

        "anomaly_events": len(events),

        "checks": checks,
    }
