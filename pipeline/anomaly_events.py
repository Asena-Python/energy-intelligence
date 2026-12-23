"""Request-scoped anomaly event aggregation."""

import numpy as np
import pandas as pd

from pipeline.contracts import PipelineRequest
from pipeline.input_validation import validate_request

from src.anomaly_detection import aggregate_anomaly_events


REQUIRED_EVENT_INPUT_COLUMNS = (
    "timestamp",
    "building_id",
    "site_id",
    "primaryspaceusage",
    "actual_kwh",
    "predicted_kwh",
    "residual_kwh",
    "absolute_residual_kwh",
    "anomaly_evaluated",
    "severity",
    "is_anomaly",
    "severity_score",
    "deviation_direction",
    "threshold_ratio",
    "threshold_source",
    "calibration_confidence",
    "critical_threshold_low_support",
)


EVENT_OUTPUT_SCHEMA = {
    "site_id": "string",
    "building_id": "string",
    "event_sequence": "int64",
    "primaryspaceusage": "string",
    "event_start": "datetime64[ns]",
    "event_end": "datetime64[ns]",
    "anomaly_hours": "int64",
    "high_hours": "int64",
    "critical_hours": "int64",
    "deviation_direction": "string",
    "max_severity_score": "int8",
    "total_actual_kwh": "float64",
    "total_predicted_kwh": "float64",
    "cumulative_residual_kwh": "float64",
    "cumulative_absolute_deviation_kwh": "float64",
    "max_absolute_residual_kwh": "float64",
    "max_threshold_ratio": "float64",
    "mean_threshold_ratio": "float64",
    "threshold_source": "string",
    "calibration_confidence": "string",
    "critical_threshold_low_support": "boolean",
    "duration_hours": "int64",
    "event_severity": "string",
    "mean_absolute_deviation_kwh": "float64",
    "event_id": "string",
    "touches_request_start": "bool",
    "touches_request_end": "bool",
    "potentially_truncated": "bool",
    "critical_event_flag": "bool",
    "multi_hour_event_flag": "bool",
    "persistent_event_flag": "bool",
}


def empty_event_output():
    """Return an empty event table with a stable schema."""

    return pd.DataFrame({
        column: pd.Series(dtype=dtype)
        for column, dtype in EVENT_OUTPUT_SCHEMA.items()
    })


def validate_event_input(anomalies, request):
    """Validate hourly anomaly records before aggregation."""

    validate_request(request)

    if not isinstance(anomalies, pd.DataFrame):
        raise TypeError(
            "Anomaly input must be a pandas DataFrame."
        )

    if anomalies.empty:
        raise ValueError(
            "Anomaly input cannot be empty."
        )

    if anomalies.columns.duplicated().any():
        raise ValueError(
            "Duplicate anomaly input columns."
        )

    missing_columns = [
        column
        for column in REQUIRED_EVENT_INPUT_COLUMNS
        if column not in anomalies.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing event input columns: {missing_columns}"
        )

    timestamps = anomalies["timestamp"]

    if not pd.api.types.is_datetime64_any_dtype(
        timestamps
    ):
        raise ValueError(
            "Event timestamps must be datetime values."
        )

    if timestamps.isna().any():
        raise ValueError(
            "Missing event timestamps."
        )

    if timestamps.dt.tz is not None:
        raise ValueError(
            "Event timestamps must be timezone-naive."
        )

    if not timestamps.eq(
        timestamps.dt.floor("h")
    ).all():
        raise ValueError(
            "Event timestamps must be hourly aligned."
        )

    if anomalies.duplicated(
        ["building_id", "timestamp"]
    ).any():
        raise ValueError(
            "Duplicate building timestamp records."
        )

    if not anomalies["building_id"].eq(
        request.building_id
    ).fillna(False).all():
        raise ValueError(
            "Event building identity mismatch."
        )

    if not anomalies["site_id"].eq(
        request.site_id
    ).fillna(False).all():
        raise ValueError(
            "Event site identity mismatch."
        )

    window_start = pd.Timestamp(
        request.start_date
    )

    window_end = (
        pd.Timestamp(request.end_date)
        + pd.Timedelta(hours=23)
    )

    if not timestamps.between(
        window_start,
        window_end,
    ).all():
        raise ValueError(
            "Event timestamps outside request window."
        )

    evaluated = anomalies["anomaly_evaluated"]

    if (
        not pd.api.types.is_bool_dtype(evaluated)
        or evaluated.isna().any()
    ):
        raise ValueError(
            "Invalid anomaly evaluation flags."
        )

    if not pd.api.types.is_bool_dtype(
        anomalies["is_anomaly"]
    ):
        raise ValueError(
            "Invalid anomaly candidate flags."
        )

    evaluated = evaluated.astype(bool)

    valid_severities = (
        "Normal",
        "Warning",
        "High",
        "Critical",
    )

    if not anomalies.loc[
        evaluated,
        "severity",
    ].isin(valid_severities).all():
        raise ValueError(
            "Invalid evaluated severity values."
        )

    if anomalies.loc[
        evaluated,
        "is_anomaly",
    ].isna().any():
        raise ValueError(
            "Missing evaluated anomaly flags."
        )

    if anomalies.loc[
        ~evaluated,
        ["severity", "is_anomaly", "severity_score"],
    ].notna().any().any():
        raise ValueError(
            "Unevaluated records contain classifications."
        )

    expected_candidates = anomalies.loc[
        evaluated,
        "severity",
    ].isin(["High", "Critical"])

    actual_candidates = anomalies.loc[
        evaluated,
        "is_anomaly",
    ].astype(bool)

    if not np.array_equal(
        expected_candidates.to_numpy(),
        actual_candidates.to_numpy(),
    ):
        raise ValueError(
            "Anomaly severity and candidate flags disagree."
        )

    return window_start, window_end


def generate_anomaly_events(
    anomalies,
    request,
):
    """Aggregate evaluated anomaly candidates into events."""

    window_start, window_end = validate_event_input(
        anomalies,
        request,
    )

    candidate_mask = (
        anomalies["anomaly_evaluated"].astype(bool)
        & anomalies["is_anomaly"].fillna(False).astype(bool)
    )

    candidates = anomalies.loc[
        candidate_mask
    ].copy()

    candidate_count = len(candidates)

    if candidate_count == 0:

        events = empty_event_output()

    else:

        # Normalize nullable pandas types for the
        # original aggregation implementation.

        string_columns = [
            "building_id",
            "site_id",
            "primaryspaceusage",
            "severity",
            "deviation_direction",
            "threshold_source",
            "calibration_confidence",
        ]

        for column in string_columns:

            if candidates[column].isna().any():
                raise ValueError(
                    f"Missing candidate metadata: {column}"
                )

            candidates[column] = (
                candidates[column].astype(str)
            )

        if candidates[
            "severity_score"
        ].isna().any():
            raise ValueError(
                "Missing candidate severity scores."
            )

        expected_scores = candidates[
            "severity"
        ].map({
            "High": 2,
            "Critical": 3,
        })

        if not np.array_equal(
            candidates["severity_score"].to_numpy(),
            expected_scores.to_numpy(),
        ):
            raise ValueError(
                "Invalid candidate severity scores."
            )

        candidates["severity_score"] = (
            candidates["severity_score"].astype("int8")
        )

        candidates["is_anomaly"] = True

        if candidates[
            "critical_threshold_low_support"
        ].isna().any():
            raise ValueError(
                "Missing critical threshold support metadata."
            )

        candidates["critical_threshold_low_support"] = (
            candidates[
                "critical_threshold_low_support"
            ].astype(bool)
        )

        numeric_columns = [
            "actual_kwh",
            "predicted_kwh",
            "residual_kwh",
            "absolute_residual_kwh",
        ]

        for column in numeric_columns:

            candidates[column] = pd.to_numeric(
                candidates[column],
                errors="raise",
            ).astype("float64")

        if not np.isfinite(
            candidates[numeric_columns].to_numpy()
        ).all():
            raise ValueError(
                "Nonfinite candidate energy values."
            )

        if candidates[
            ["actual_kwh", "predicted_kwh"]
        ].lt(0).any().any():
            raise ValueError(
                "Negative candidate energy values."
            )

        if not np.allclose(
            candidates["residual_kwh"],
            candidates["actual_kwh"]
            - candidates["predicted_kwh"],
        ):
            raise ValueError(
                "Candidate residual values are inconsistent."
            )

        if not np.allclose(
            candidates["absolute_residual_kwh"],
            candidates["residual_kwh"].abs(),
        ):
            raise ValueError(
                "Candidate absolute residuals are inconsistent."
            )

        expected_directions = np.where(
            candidates["residual_kwh"].gt(0),
            "Above Expected",
            np.where(
                candidates["residual_kwh"].lt(0),
                "Below Expected",
                "No Deviation",
            ),
        )

        if not np.array_equal(
            candidates["deviation_direction"].to_numpy(),
            expected_directions,
        ):
            raise ValueError(
                "Candidate deviation directions are inconsistent."
            )

        candidates["threshold_ratio"] = pd.to_numeric(
            candidates["threshold_ratio"],
            errors="raise",
        ).astype("float64")

        if (
            np.isinf(candidates["threshold_ratio"]).any()
            or candidates["threshold_ratio"].lt(0).any()
        ):
            raise ValueError(
                "Invalid candidate threshold ratios."
            )

        # Reuse the original event aggregation algorithm.

        events = aggregate_anomaly_events(
            candidates
        )

        # Identify request-window boundaries.

        events["touches_request_start"] = (
            events["event_start"].eq(window_start)
        )

        events["touches_request_end"] = (
            events["event_end"].eq(window_end)
        )

        events["potentially_truncated"] = (
            events["touches_request_start"]
            | events["touches_request_end"]
        )

        events["critical_event_flag"] = (
            events["event_severity"].eq("Critical")
        )

        events["multi_hour_event_flag"] = (
            events["duration_hours"].gt(1)
        )

        events["persistent_event_flag"] = (
            events["duration_hours"].ge(24)
        )

        events = events[
            list(EVENT_OUTPUT_SCHEMA)
        ].astype(EVENT_OUTPUT_SCHEMA)

        # Validate aggregation integrity.

        if events.empty:
            raise RuntimeError(
                "Anomaly candidates produced no events."
            )

        if events["event_id"].duplicated().any():
            raise RuntimeError(
                "Duplicate request-scoped event identifiers."
            )

        if int(
            events["anomaly_hours"].sum()
        ) != candidate_count:
            raise RuntimeError(
                "Anomaly hour accounting mismatch."
            )

        if not events["duration_hours"].eq(
            events["anomaly_hours"]
        ).all():
            raise RuntimeError(
                "Event duration and anomaly hours disagree."
            )

        if not events["anomaly_hours"].eq(
            events["high_hours"]
            + events["critical_hours"]
        ).all():
            raise RuntimeError(
                "Event severity accounting mismatch."
            )

        energy_accounting = {
            "total_actual_kwh": "actual_kwh",
            "total_predicted_kwh": "predicted_kwh",
            "cumulative_residual_kwh": "residual_kwh",
            "cumulative_absolute_deviation_kwh":
                "absolute_residual_kwh",
        }

        for event_column, hourly_column in (
            energy_accounting.items()
        ):

            if not np.isclose(
                events[event_column].sum(),
                candidates[hourly_column].sum(),
            ):
                raise RuntimeError(
                    f"Event energy accounting mismatch: "
                    f"{event_column}"
                )

        if np.isinf(
            events[
                [
                    "max_threshold_ratio",
                    "mean_threshold_ratio",
                ]
            ].to_numpy()
        ).any():
            raise RuntimeError(
                "Infinite event threshold ratios."
            )

    summary = {
        "hourly_input_records": len(anomalies),

        "anomaly_candidate_records": candidate_count,

        "total_events": len(events),

        "high_events": int(
            events["event_severity"].eq("High").sum()
        ),

        "critical_events": int(
            events["critical_event_flag"].sum()
        ),

        "single_hour_events": int(
            events["duration_hours"].eq(1).sum()
        ),

        "multi_hour_events": int(
            events["multi_hour_event_flag"].sum()
        ),

        "persistent_events": int(
            events["persistent_event_flag"].sum()
        ),

        "above_expected_events": int(
            events["deviation_direction"]
            .eq("Above Expected").sum()
        ),

        "below_expected_events": int(
            events["deviation_direction"]
            .eq("Below Expected").sum()
        ),

        "total_anomaly_hours": int(
            events["anomaly_hours"].sum()
        ),

        "maximum_event_duration_hours": (
            int(events["duration_hours"].max())
            if not events.empty
            else None
        ),

        "total_cumulative_residual_kwh": float(
            events["cumulative_residual_kwh"].sum()
        ),

        "total_absolute_deviation_kwh": float(
            events[
                "cumulative_absolute_deviation_kwh"
            ].sum()
        ),

        "request_start_boundary_events": int(
            events["touches_request_start"].sum()
        ),

        "request_end_boundary_events": int(
            events["touches_request_end"].sum()
        ),

        "potentially_truncated_events": int(
            events["potentially_truncated"].sum()
        ),

        "unaccounted_candidate_records": (
            candidate_count
            - int(events["anomaly_hours"].sum())
        ),

        "event_scope": "Requested Historical Window",

        "event_id_scope": "Request",

        "persistent_event_threshold_hours": 24,

        "full_event_history_guaranteed": False,

        "confirmed_fault_detection": False,

        "energy_savings_estimated": False,
    }

    return events, summary
