"""Structured anomaly outputs and request-level summaries."""

import numpy as np
import pandas as pd

from pipeline.contracts import PipelineRequest

from pipeline.input_validation import validate_request

from pipeline.anomaly_detection import (
    generate_hourly_anomalies,
)

from pipeline.anomaly_events import (
    EVENT_OUTPUT_SCHEMA,
    generate_anomaly_events,
)


ANOMALY_OUTPUT_VERSION = "1.0.0"

SEVERITY_LEVELS = (
    "Normal",
    "Warning",
    "High",
    "Critical",
)


def build_anomaly_summary(
    anomalies,
    events,
    hourly_summary,
    event_summary,
    request,
):
    """Build a consistent request-level anomaly summary."""

    validate_request(request)

    if not isinstance(anomalies, pd.DataFrame):
        raise TypeError(
            "Hourly anomalies must be a DataFrame."
        )

    if not isinstance(events, pd.DataFrame):
        raise TypeError(
            "Anomaly events must be a DataFrame."
        )

    if anomalies.empty:
        raise ValueError(
            "Hourly anomaly output cannot be empty."
        )

    if list(events.columns) != list(EVENT_OUTPUT_SCHEMA):
        raise ValueError(
            "Unexpected anomaly event output schema."
        )

    total_records = len(anomalies)

    evaluated_mask = (
        anomalies["anomaly_evaluated"].astype(bool)
    )

    evaluated = anomalies.loc[
        evaluated_mask
    ]

    evaluated_count = len(evaluated)

    unevaluated_count = (
        total_records - evaluated_count
    )

    candidate_mask = (
        evaluated_mask
        & anomalies["is_anomaly"]
        .fillna(False).astype(bool)
    )

    candidates = anomalies.loc[
        candidate_mask
    ]

    candidate_count = len(candidates)

    expected_records = (
        (request.end_date - request.start_date).days
        + 1
    ) * 24

    if total_records > expected_records:
        raise RuntimeError(
            "Hourly records exceed expected window size."
        )

    missing_hourly_records = (
        expected_records - total_records
    )

    severity_distribution = {
        level: int(
            evaluated["severity"].eq(level).sum()
        )
        for level in SEVERITY_LEVELS
    }

    severity_distribution_pct = {
        level: (
            count / evaluated_count * 100.0
            if evaluated_count > 0
            else None
        )
        for level, count
        in severity_distribution.items()
    }

    status_distribution = {
        str(status): int(count)
        for status, count
        in anomalies[
            "anomaly_evaluation_status"
        ].value_counts().items()
    }

    threshold_source_distribution = {
        str(source): int(count)
        for source, count
        in evaluated[
            "threshold_source"
        ].value_counts().items()
    }

    confidence_distribution = {
        str(confidence): int(count)
        for confidence, count
        in evaluated[
            "calibration_confidence"
        ].value_counts().items()
    }

    low_support_count = int(
        evaluated[
            "critical_threshold_low_support"
        ].fillna(False).sum()
    )

    actual_unavailable_count = int(
        anomalies[
            "anomaly_evaluation_status"
        ].eq("Actual Unavailable").sum()
    )

    threshold_unavailable_count = int(
        anomalies[
            "anomaly_evaluation_status"
        ].eq("Threshold Unavailable").sum()
    )

    threshold_covered_count = int(
        anomalies["threshold_available"].sum()
    )

    above_expected_count = int(
        candidates[
            "deviation_direction"
        ].eq("Above Expected").sum()
    )

    below_expected_count = int(
        candidates[
            "deviation_direction"
        ].eq("Below Expected").sum()
    )

    undefined_ratio_count = int(
        evaluated["threshold_ratio"].isna().sum()
    )

    anomaly_rate_pct = (
        candidate_count / evaluated_count * 100.0
        if evaluated_count > 0
        else None
    )

    critical_rate_pct = (
        severity_distribution["Critical"]
        / evaluated_count * 100.0
        if evaluated_count > 0
        else None
    )

    # Cross-stage accounting checks.

    if hourly_summary["forecast_records"] != total_records:
        raise RuntimeError(
            "Hourly record accounting mismatch."
        )

    if hourly_summary["evaluated_records"] != evaluated_count:
        raise RuntimeError(
            "Evaluated record accounting mismatch."
        )

    if (
        hourly_summary["unevaluated_records"]
        != unevaluated_count
    ):
        raise RuntimeError(
            "Unevaluated record accounting mismatch."
        )

    if (
        hourly_summary["anomaly_candidate_records"]
        != candidate_count
    ):
        raise RuntimeError(
            "Hourly candidate accounting mismatch."
        )

    if (
        event_summary["anomaly_candidate_records"]
        != candidate_count
    ):
        raise RuntimeError(
            "Event candidate accounting mismatch."
        )

    if event_summary["total_events"] != len(events):
        raise RuntimeError(
            "Event count accounting mismatch."
        )

    if sum(severity_distribution.values()) != evaluated_count:
        raise RuntimeError(
            "Severity distribution accounting mismatch."
        )

    if (
        severity_distribution["High"]
        + severity_distribution["Critical"]
        != candidate_count
    ):
        raise RuntimeError(
            "Candidate severity accounting mismatch."
        )

    if sum(status_distribution.values()) != total_records:
        raise RuntimeError(
            "Evaluation status accounting mismatch."
        )

    if (
        actual_unavailable_count
        + threshold_unavailable_count
        != unevaluated_count
    ):
        raise RuntimeError(
            "Unevaluated status accounting mismatch."
        )

    if (
        above_expected_count
        + below_expected_count
        != candidate_count
    ):
        raise RuntimeError(
            "Candidate direction accounting mismatch."
        )

    if int(events["anomaly_hours"].sum()) != candidate_count:
        raise RuntimeError(
            "Event anomaly hour accounting mismatch."
        )

    if event_summary["unaccounted_candidate_records"] != 0:
        raise RuntimeError(
            "Unaccounted anomaly candidates detected."
        )

    if not np.isclose(
        events["cumulative_absolute_deviation_kwh"].sum(),
        candidates["absolute_residual_kwh"].sum(),
    ):
        raise RuntimeError(
            "Absolute deviation accounting mismatch."
        )

    if not np.isclose(
        events["cumulative_residual_kwh"].sum(),
        candidates["residual_kwh"].sum(),
    ):
        raise RuntimeError(
            "Signed deviation accounting mismatch."
        )

    if np.isinf(
        evaluated["threshold_ratio"].to_numpy(
            dtype="float64"
        )
    ).any():
        raise RuntimeError(
            "Infinite hourly threshold ratios detected."
        )

    # Distinguish absent evidence from normal operation.

    if evaluated_count == 0:

        assessment_status = "Not Evaluated"

    elif evaluated_count < expected_records:

        assessment_status = "Partially Evaluated"

    else:

        assessment_status = "Evaluated"

    limitations = [
        (
            "Statistical anomalies are inspection "
            "candidates, not confirmed equipment faults."
        ),
        (
            "Energy deviations do not represent "
            "verified energy losses or savings."
        ),
        (
            "Events are restricted to the requested "
            "historical window."
        ),
        (
            "Event identifiers are request-scoped "
            "and may change across date selections."
        ),
    ]

    if missing_hourly_records > 0:

        limitations.append(
            "Some expected hourly records are missing."
        )

    if actual_unavailable_count > 0:

        limitations.append(
            "Some hourly records lack eligible "
            "observed consumption."
        )

    if threshold_unavailable_count > 0:

        limitations.append(
            "Some records cannot be evaluated "
            "because thresholds are unavailable."
        )

    if low_support_count > 0:

        limitations.append(
            "Critical thresholds have limited "
            "statistical tail support."
        )

    if undefined_ratio_count > 0:

        limitations.append(
            "Some threshold ratios are undefined."
        )

    if event_summary["potentially_truncated_events"] > 0:

        limitations.append(
            "Events touching request boundaries "
            "may continue outside the selected window."
        )

    if evaluated_count == 0:

        limitations.append(
            "No eligible anomaly evaluation is "
            "available for this request."
        )

    summary = {
        "output_version": ANOMALY_OUTPUT_VERSION,

        "request": {
            "site_id": request.site_id,
            "building_id": request.building_id,
            "start_date": request.start_date.isoformat(),
            "end_date": request.end_date.isoformat(),
        },

        "assessment_status": assessment_status,

        "coverage": {
            "expected_hourly_records": expected_records,
            "loaded_hourly_records": total_records,
            "missing_hourly_records": missing_hourly_records,
            "evaluated_records": evaluated_count,
            "unevaluated_records": unevaluated_count,
            "actual_unavailable_records":
                actual_unavailable_count,
            "threshold_unavailable_records":
                threshold_unavailable_count,
            "threshold_covered_records":
                threshold_covered_count,
            "record_coverage_pct":
                total_records / expected_records * 100.0,
            "evaluation_coverage_pct":
                evaluated_count / expected_records * 100.0,
            "evaluation_eligibility_pct":
                evaluated_count / total_records * 100.0,
            "threshold_coverage_pct":
                threshold_covered_count / total_records * 100.0,
            "evaluation_status_distribution":
                status_distribution,
        },

        "hourly_anomalies": {
            "anomaly_candidate_records": candidate_count,
            "anomaly_rate_pct": anomaly_rate_pct,
            "critical_rate_pct": critical_rate_pct,
            "severity_distribution": severity_distribution,
            "severity_distribution_pct":
                severity_distribution_pct,
            "above_expected_records": above_expected_count,
            "below_expected_records": below_expected_count,
            "total_signed_deviation_kwh": (
                float(candidates["residual_kwh"].sum())
                if evaluated_count > 0
                else None
            ),
            "total_absolute_deviation_kwh": (
                float(
                    candidates["absolute_residual_kwh"].sum()
                )
                if evaluated_count > 0
                else None
            ),
        },

        "events": {
            "total_events": len(events),
            "high_events": event_summary["high_events"],
            "critical_events":
                event_summary["critical_events"],
            "single_hour_events":
                event_summary["single_hour_events"],
            "multi_hour_events":
                event_summary["multi_hour_events"],
            "persistent_events":
                event_summary["persistent_events"],
            "total_anomaly_hours":
                event_summary["total_anomaly_hours"],
            "maximum_event_duration_hours":
                event_summary[
                    "maximum_event_duration_hours"
                ],
            "potentially_truncated_events":
                event_summary[
                    "potentially_truncated_events"
                ],
            "request_start_boundary_events":
                event_summary[
                    "request_start_boundary_events"
                ],
            "request_end_boundary_events":
                event_summary[
                    "request_end_boundary_events"
                ],
            "event_id_scope": "Request",
            "persistent_event_threshold_hours": 24,
        },

        "threshold_quality": {
            "threshold_source_distribution":
                threshold_source_distribution,
            "calibration_confidence_distribution":
                confidence_distribution,
            "low_support_critical_threshold_records":
                low_support_count,
            "undefined_threshold_ratio_records":
                undefined_ratio_count,
            "critical_threshold_support_limited":
                low_support_count > 0,
            "threshold_recalibration_performed": False,
        },

        "methodology": {
            "execution_mode": "Historical Inference",
            "assessment_scope": "Requested Historical Window",
            "anomaly_candidate_levels": [
                "High",
                "Critical",
            ],
            "anomaly_rate_denominator":
                "Evaluated Hourly Records",
            "evaluation_coverage_denominator":
                "Expected Hourly Records",
            "threshold_coverage_denominator":
                "Loaded Hourly Records",
            "full_event_history_guaranteed": False,
            "confirmed_fault_detection": False,
            "energy_savings_estimated": False,
            "risk_score_recalculated": False,
            "live_data_enabled": False,
            "retraining_performed": False,
        },

        "limitations": limitations,

        "integrity": {
            "hourly_records_preserved": True,
            "severity_accounting_validated": True,
            "event_accounting_validated": True,
            "energy_accounting_validated": True,
            "unaccounted_candidate_records": 0,
        },
    }

    return summary


def generate_anomaly_output(
    forecasts,
    thresholds,
    request,
):
    """Execute the complete request-level anomaly stage."""

    validate_request(request)

    anomalies, hourly_summary = (
        generate_hourly_anomalies(
            forecasts,
            thresholds,
        )
    )

    events, event_summary = (
        generate_anomaly_events(
            anomalies,
            request,
        )
    )

    summary = build_anomaly_summary(
        anomalies,
        events,
        hourly_summary,
        event_summary,
        request,
    )

    return anomalies, events, summary
