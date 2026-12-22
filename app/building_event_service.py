"""Building-level historical anomaly event analytics."""

import numpy as np
import pandas as pd

from app.building_forecast_service import (
    validate_forecast_period,
)

from app.building_anomaly_service import (
    get_building_anomaly_analysis,
)


EVENT_REQUIRED_COLUMNS = (
    "event_id",
    "building_id",
    "site_id",
    "event_start",
    "event_end",
    "duration_hours",
    "anomaly_hours",
    "high_hours",
    "critical_hours",
    "event_severity",
    "deviation_direction",
    "critical_event_flag",
    "persistent_event_flag",
    "cumulative_absolute_deviation_kwh",
)

SELECTED_PERIOD_COLUMNS = (
    "selected_event_start",
    "selected_event_end",
    "selected_duration_hours",
    "selected_high_hours",
    "selected_critical_hours",
    "selected_event_severity",
    "selected_absolute_deviation_kwh",
    "event_crosses_date_boundary",
)


# ============================================================
# EVENT DATA PREPARATION
# ============================================================

def prepare_building_events(
    hourly,
    events,
    building_id,
    site_id,
    start_date,
    end_date,
):
    """Preserve original events and calculate selected-period values."""

    validate_forecast_period(start_date, end_date)

    if not isinstance(hourly, pd.DataFrame):
        raise TypeError("Hourly data must be a DataFrame.")

    if not isinstance(events, pd.DataFrame):
        raise TypeError("Event data must be a DataFrame.")

    if not events.columns.is_unique:
        raise ValueError("Duplicate event columns.")

    result = events.copy(deep=True)

    candidates = hourly.loc[
        hourly["is_anomaly"]
    ].copy()

    candidates["timestamp"] = pd.to_datetime(
        candidates["timestamp"]
    )

    if not candidates["timestamp"].is_unique:
        raise ValueError("Duplicate anomaly timestamps.")

    if not candidates["building_id"].eq(building_id).all():
        raise ValueError("Hourly building mismatch.")

    if not candidates["site_id"].eq(site_id).all():
        raise ValueError("Hourly site mismatch.")

    period_start = pd.Timestamp(start_date)

    period_end = (
        pd.Timestamp(end_date)
        + pd.Timedelta(days=1)
        - pd.Timedelta(hours=1)
    )

    if not candidates["timestamp"].between(
        period_start, period_end
    ).all():
        raise ValueError("Anomaly outside selected period.")

    if result.empty:

        if not candidates.empty:
            raise ValueError(
                "Anomaly observations have no matching events."
            )

        return result.reindex(
            columns=list(dict.fromkeys(
                list(result.columns)
                + list(EVENT_REQUIRED_COLUMNS)
                + list(SELECTED_PERIOD_COLUMNS)
            ))
        )

    missing = set(EVENT_REQUIRED_COLUMNS) - set(result.columns)

    if missing:
        raise ValueError(
            f"Missing event columns: {sorted(missing)}"
        )

    if (
        result["event_id"].isna().any()
        or not result["event_id"].is_unique
    ):
        raise ValueError("Invalid event identifiers.")

    if not result["building_id"].eq(building_id).all():
        raise ValueError("Event building mismatch.")

    if not result["site_id"].eq(site_id).all():
        raise ValueError("Event site mismatch.")

    result["event_start"] = pd.to_datetime(
        result["event_start"]
    )

    result["event_end"] = pd.to_datetime(
        result["event_end"]
    )

    if result[
        ["event_start", "event_end"]
    ].isna().any().any():
        raise ValueError("Invalid event timestamps.")

    if not result["event_start"].le(
        result["event_end"]
    ).all():
        raise ValueError("Invalid event boundaries.")

    if not (
        result["event_start"].le(period_end)
        & result["event_end"].ge(period_start)
    ).all():
        raise ValueError("Event outside selected period.")

    expected_duration = (
        result["event_end"] - result["event_start"]
    ).dt.total_seconds() / 3600 + 1

    if not np.allclose(
        result["duration_hours"],
        expected_duration,
    ):
        raise ValueError("Original event duration mismatch.")

    if not result["anomaly_hours"].eq(
        result["duration_hours"]
    ).all():
        raise ValueError("Original anomaly hours mismatch.")

    if not (
        result["high_hours"] + result["critical_hours"]
    ).eq(result["anomaly_hours"]).all():
        raise ValueError("Original severity hours mismatch.")

    if not result["deviation_direction"].isin(
        ["Above Expected", "Below Expected"]
    ).all():
        raise ValueError("Invalid event direction.")

    selected_records = []
    assigned_timestamps = set()

    for _, event in result.iterrows():

        selected_start = max(
            event["event_start"],
            period_start,
        )

        selected_end = min(
            event["event_end"],
            period_end,
        )

        selected = candidates.loc[
            candidates["timestamp"].between(
                selected_start,
                selected_end,
            )
        ].copy()

        expected_hours = int(
            (selected_end - selected_start)
            .total_seconds() / 3600
        ) + 1

        if len(selected) != expected_hours:
            raise ValueError(
                "Selected event hours do not reconcile."
            )

        if not selected["deviation_direction"].eq(
            event["deviation_direction"]
        ).all():
            raise ValueError("Event direction mismatch.")

        timestamps = set(selected["timestamp"])

        if assigned_timestamps.intersection(timestamps):
            raise ValueError("Overlapping event assignments.")

        assigned_timestamps.update(timestamps)

        high_hours = int(
            selected["severity"].eq("High").sum()
        )

        critical_hours = int(
            selected["severity"].eq("Critical").sum()
        )

        if high_hours + critical_hours != len(selected):
            raise ValueError("Selected severity mismatch.")

        deviation = float(
            selected["absolute_residual_kwh"].sum()
        )

        if not np.isfinite(deviation) or deviation < 0:
            raise ValueError("Invalid event energy deviation.")

        original_deviation = float(
            event["cumulative_absolute_deviation_kwh"]
        )

        if (
            not np.isfinite(original_deviation)
            or original_deviation < 0
        ):
            raise ValueError("Invalid original deviation.")

        if (
            deviation > original_deviation
            and not np.isclose(
                deviation,
                original_deviation,
            )
        ):
            raise ValueError("Selected deviation exceeds event.")

        selected_records.append({
            "selected_event_start": selected_start,
            "selected_event_end": selected_end,
            "selected_duration_hours": len(selected),
            "selected_high_hours": high_hours,
            "selected_critical_hours": critical_hours,
            "selected_event_severity": (
                "Critical" if critical_hours > 0 else "High"
            ),
            "selected_absolute_deviation_kwh": deviation,
            "event_crosses_date_boundary": (
                selected_start != event["event_start"]
                or selected_end != event["event_end"]
            ),
        })

    if assigned_timestamps != set(candidates["timestamp"]):
        raise ValueError("Unassigned anomaly observations.")

    selected_data = pd.DataFrame(
        selected_records,
        index=result.index,
    )

    for column in SELECTED_PERIOD_COLUMNS:
        result[column] = selected_data[column]

    return result.sort_values(
        ["selected_event_start", "event_id"]
    ).reset_index(drop=True)


# ============================================================
# EVENT PERFORMANCE SUMMARY
# ============================================================

def calculate_building_event_summary(
    events,
    anomaly_summary,
):
    """Summarize original and selected-period event indicators."""

    available = anomaly_summary[
        "anomaly_evaluation_available"
    ]

    summary = {
        "event_evaluation_available": available,
        "event_count": None,
        "critical_event_count": None,
        "persistent_event_count": None,
        "selected_critical_event_count": None,
        "selected_persistent_event_count": None,
        "boundary_crossing_event_count": None,
        "maximum_original_duration_hours": None,
        "average_original_duration_hours": None,
        "maximum_selected_duration_hours": None,
        "average_selected_duration_hours": None,
        "selected_anomaly_hours": None,
        "selected_absolute_deviation_kwh": None,
    }

    if not available:
        return summary

    selected_hours = int(
        events["selected_duration_hours"].sum()
    )

    selected_deviation = float(
        events["selected_absolute_deviation_kwh"].sum()
    )

    if selected_hours != anomaly_summary["anomaly_records"]:
        raise ValueError("Event anomaly hours mismatch.")

    if not np.isclose(
        selected_deviation,
        anomaly_summary["absolute_anomaly_deviation_kwh"],
    ):
        raise ValueError("Event energy deviation mismatch.")

    summary.update({
        "event_count": len(events),
        "critical_event_count": int(
            events["critical_event_flag"].sum()
        ),
        "persistent_event_count": int(
            events["persistent_event_flag"].sum()
        ),
        "selected_critical_event_count": int(
            events["selected_critical_hours"].gt(0).sum()
        ),
        "selected_persistent_event_count": int(
            events["selected_duration_hours"].ge(24).sum()
        ),
        "boundary_crossing_event_count": int(
            events["event_crosses_date_boundary"].sum()
        ),
        "selected_anomaly_hours": selected_hours,
        "selected_absolute_deviation_kwh": selected_deviation,
    })

    if not events.empty:

        summary.update({
            "maximum_original_duration_hours": int(
                events["duration_hours"].max()
            ),
            "average_original_duration_hours": float(
                events["duration_hours"].mean()
            ),
            "maximum_selected_duration_hours": int(
                events["selected_duration_hours"].max()
            ),
            "average_selected_duration_hours": float(
                events["selected_duration_hours"].mean()
            ),
        })

    return summary


# ============================================================
# INTEGRATED EVENT SERVICE
# ============================================================

def get_building_event_analysis(
    detail,
    start_date,
    end_date,
    anomaly_result=None,
):
    """Retrieve event analytics without recalibrating anomalies."""

    validate_forecast_period(start_date, end_date)

    if anomaly_result is None:

        anomaly_result = get_building_anomaly_analysis(
            detail,
            start_date,
            end_date,
        )

    building_id = detail["building_id"]
    site_id = detail["profile"]["site_id"]

    if anomaly_result["building_id"] != building_id:
        raise ValueError("Anomaly result building mismatch.")

    if anomaly_result["site_id"] != site_id:
        raise ValueError("Anomaly result site mismatch.")

    anomaly_summary = anomaly_result["summary"]

    if (
        anomaly_summary["start_date"] != start_date.isoformat()
        or anomaly_summary["end_date"] != end_date.isoformat()
    ):
        raise ValueError("Anomaly result date mismatch.")

    events = prepare_building_events(
        anomaly_result["hourly"],
        anomaly_result["events"],
        building_id,
        site_id,
        start_date,
        end_date,
    )

    summary = calculate_building_event_summary(
        events,
        anomaly_summary,
    )

    return {
        "building_id": building_id,
        "site_id": site_id,
        "events": events,
        "summary": summary,
    }
