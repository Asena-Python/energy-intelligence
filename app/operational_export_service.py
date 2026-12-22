"""Building-level operational CSV exports."""

import pandas as pd

from app.export_service import create_csv_export
from app.building_forecast_service import (
    validate_forecast_period,
)


FORECAST_EXPORT_COLUMNS = [
    "timestamp",
    "building_id",
    "site_id",
    "actual_kwh",
    "predicted_kwh",
    "residual_kwh",
    "absolute_residual_kwh",
]


ANOMALY_EXPORT_COLUMNS = [
    "timestamp",
    "building_id",
    "site_id",
    "primaryspaceusage",
    "actual_kwh",
    "predicted_kwh",
    "residual_kwh",
    "absolute_residual_kwh",
    "warning_threshold_kwh",
    "high_threshold_kwh",
    "critical_threshold_kwh",
    "threshold_source",
    "calibration_confidence",
    "critical_threshold_low_support",
    "severity",
    "is_anomaly",
    "deviation_direction",
    "severity_score",
    "threshold_ratio",
]


EVENT_EXPORT_COLUMNS = [
    "event_id",
    "building_id",
    "site_id",
    "primaryspaceusage",
    "event_start",
    "event_end",
    "duration_hours",
    "event_severity",
    "deviation_direction",
    "anomaly_hours",
    "high_hours",
    "critical_hours",
    "total_actual_kwh",
    "total_predicted_kwh",
    "cumulative_residual_kwh",
    "cumulative_absolute_deviation_kwh",
    "max_absolute_residual_kwh",
    "threshold_source",
    "calibration_confidence",
    "critical_threshold_low_support",
    "critical_event_flag",
    "persistent_event_flag",
    "selected_event_start",
    "selected_event_end",
    "selected_duration_hours",
    "selected_high_hours",
    "selected_critical_hours",
    "selected_event_severity",
    "selected_absolute_deviation_kwh",
    "event_crosses_date_boundary",
]


def prepare_operational_export(
    data,
    columns,
    building_id,
    site_id,
    unique_columns,
    sort_columns,
):
    """Validate operational export scope and structure."""

    if data.empty:
        return data.reindex(columns=columns).copy()

    missing = [
        column for column in columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing operational export columns: {missing}"
        )

    if not data["building_id"].eq(building_id).all():
        raise ValueError("Building export scope mismatch.")

    if not data["site_id"].eq(site_id).all():
        raise ValueError("Site export scope mismatch.")

    if data.duplicated(subset=unique_columns).any():
        raise ValueError(
            "Duplicate operational export records."
        )

    return (
        data.loc[:, columns]
        .sort_values(sort_columns)
        .reset_index(drop=True)
    )


def validate_export_date_scope(data, start_date, end_date):
    """Ensure operational records match the selected period."""

    if data.empty:
        return

    start = pd.Timestamp(start_date).normalize()
    end_exclusive = (
        pd.Timestamp(end_date).normalize()
        + pd.Timedelta(days=1)
    )

    if "timestamp" in data.columns:
        date_columns = ["timestamp"]

    elif "selected_event_start" in data.columns:
        date_columns = [
            "selected_event_start",
            "selected_event_end",
        ]

    else:
        raise ValueError(
            "Operational export date columns unavailable."
        )

    for column in date_columns:

        timestamps = pd.to_datetime(
            data[column], errors="raise"
        )

        if timestamps.isna().any():
            raise ValueError(
                f"Missing export timestamps: {column}"
            )

        valid = (
            timestamps.ge(start)
            & timestamps.lt(end_exclusive)
        )

        if not valid.all():
            raise ValueError(
                f"Export date scope mismatch: {column}"
            )

    if "selected_event_start" in data.columns:

        event_start = pd.to_datetime(
            data["selected_event_start"]
        )

        event_end = pd.to_datetime(
            data["selected_event_end"]
        )

        if event_start.gt(event_end).any():
            raise ValueError(
                "Invalid selected event date order."
            )


def create_operational_export(
    data,
    export_name,
    columns,
    building_id,
    site_id,
    start_date,
    end_date,
    unique_columns,
    sort_columns,
):
    """Create a scoped operational CSV payload."""

    validate_forecast_period(start_date, end_date)

    prepared = prepare_operational_export(
        data=data,
        columns=columns,
        building_id=building_id,
        site_id=site_id,
        unique_columns=unique_columns,
        sort_columns=sort_columns,
    )

    validate_export_date_scope(
        prepared,
        start_date,
        end_date,
    )

    return create_csv_export(
        data=prepared,
        export_name=export_name,
        columns=columns,
        building_id=building_id,
        site_id=site_id,
        start_date=start_date,
        end_date=end_date,
    )


def create_forecast_export(
    forecast_result,
    start_date,
    end_date,
):
    """Export historical one-hour-ahead predictions."""

    return create_operational_export(
        data=forecast_result["predictions"],
        export_name="energy_forecast",
        columns=FORECAST_EXPORT_COLUMNS,
        building_id=forecast_result["building_id"],
        site_id=forecast_result["site_id"],
        start_date=start_date,
        end_date=end_date,
        unique_columns=["building_id", "timestamp"],
        sort_columns=["timestamp"],
    )


def create_anomaly_export(
    anomaly_result,
    start_date,
    end_date,
    anomalies_only=False,
):
    """Export hourly anomaly evaluation records."""

    data = anomaly_result["hourly"]

    if anomalies_only and not data.empty:
        data = data.loc[data["is_anomaly"].eq(True)]

    export_name = (
        "anomaly_records"
        if anomalies_only
        else "hourly_anomaly_evaluation"
    )

    return create_operational_export(
        data=data,
        export_name=export_name,
        columns=ANOMALY_EXPORT_COLUMNS,
        building_id=anomaly_result["building_id"],
        site_id=anomaly_result["site_id"],
        start_date=start_date,
        end_date=end_date,
        unique_columns=["building_id", "timestamp"],
        sort_columns=["timestamp"],
    )


def create_event_export(
    event_result,
    start_date,
    end_date,
):
    """Export anomaly events and selected-period metrics."""

    return create_operational_export(
        data=event_result["events"],
        export_name="anomaly_events",
        columns=EVENT_EXPORT_COLUMNS,
        building_id=event_result["building_id"],
        site_id=event_result["site_id"],
        start_date=start_date,
        end_date=end_date,
        unique_columns=["event_id"],
        sort_columns=["selected_event_start", "event_id"],
    )
