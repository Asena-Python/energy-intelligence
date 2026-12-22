"""Building-level historical anomaly analytics."""

import numpy as np
import pandas as pd

from app.anomaly_service import (
    load_hourly_anomalies,
    load_anomaly_events,
    calculate_anomaly_kpis,
)

from app.building_forecast_service import (
    validate_forecast_period,
    validate_building_forecast,
)


SEVERITY_LEVELS = (
    "Normal",
    "Warning",
    "High",
    "Critical",
)

ANOMALY_COLUMNS = (
    "timestamp",
    "building_id",
    "site_id",
    "actual_kwh",
    "predicted_kwh",
    "residual_kwh",
    "absolute_residual_kwh",
    "warning_threshold_kwh",
    "high_threshold_kwh",
    "critical_threshold_kwh",
    "severity",
    "is_anomaly",
    "deviation_direction",
    "calibration_confidence",
    "critical_threshold_low_support",
)


# ============================================================
# HOURLY ANOMALY DATA VALIDATION
# ============================================================

def validate_building_anomalies(
    data,
    building_id,
    site_id,
    start_date,
    end_date,
):
    """Validate stored building-level anomaly observations."""

    validate_forecast_period(start_date, end_date)

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Anomaly data must be a DataFrame.")

    if not data.columns.is_unique:
        raise ValueError("Duplicate anomaly columns.")

    if data.empty:
        return data.reindex(
            columns=list(dict.fromkeys(
                list(data.columns) + list(ANOMALY_COLUMNS)
            ))
        ).copy()

    missing = set(ANOMALY_COLUMNS) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing anomaly columns: {sorted(missing)}"
        )

    result = validate_building_forecast(
        data,
        building_id,
        start_date,
        end_date,
    )

    if not result["site_id"].eq(site_id).fillna(False).all():
        raise ValueError("Anomaly site mismatch.")

    if not result["severity"].isin(SEVERITY_LEVELS).all():
        raise ValueError("Invalid anomaly severity.")

    if not pd.api.types.is_bool_dtype(
        result["is_anomaly"]
    ):
        raise TypeError("Invalid anomaly flag type.")

    if result["is_anomaly"].isna().any():
        raise ValueError("Missing anomaly flags.")

    expected_flags = result["severity"].isin(
        ["High", "Critical"]
    )

    if not result["is_anomaly"].eq(expected_flags).all():
        raise ValueError("Anomaly flag mismatch.")

    threshold_columns = [
        "warning_threshold_kwh",
        "high_threshold_kwh",
        "critical_threshold_kwh",
    ]

    for column in threshold_columns:

        result[column] = pd.to_numeric(
            result[column],
            errors="raise",
        )

        if not np.isfinite(result[column]).all():
            raise ValueError("Non-finite anomaly threshold.")

        if result[column].lt(0).any():
            raise ValueError("Negative anomaly threshold.")

    warning = result["warning_threshold_kwh"]
    high = result["high_threshold_kwh"]
    critical = result["critical_threshold_kwh"]

    if not (
        warning.le(high) & high.le(critical)
    ).all():
        raise ValueError("Invalid anomaly threshold order.")

    absolute_error = result["absolute_residual_kwh"]

    expected_severity = np.select(
        [
            absolute_error.gt(critical),
            absolute_error.gt(high),
            absolute_error.gt(warning),
        ],
        [
            "Critical",
            "High",
            "Warning",
        ],
        default="Normal",
    )

    if not result["severity"].eq(
        expected_severity
    ).all():
        raise ValueError("Stored anomaly severity mismatch.")

    candidates = result.loc[result["is_anomaly"]]

    if not candidates["deviation_direction"].isin(
        ["Above Expected", "Below Expected"]
    ).all():
        raise ValueError("Invalid anomaly direction.")

    above = candidates["deviation_direction"].eq(
        "Above Expected"
    )

    below = candidates["deviation_direction"].eq(
        "Below Expected"
    )

    if not candidates.loc[
        above, "residual_kwh"
    ].gt(0).all():
        raise ValueError("Above-expected direction mismatch.")

    if not candidates.loc[
        below, "residual_kwh"
    ].lt(0).all():
        raise ValueError("Below-expected direction mismatch.")

    return result


# ============================================================
# ANOMALY PERFORMANCE SUMMARY
# ============================================================

def calculate_building_anomaly_summary(
    hourly,
    events,
    building_id,
    site_id,
    start_date,
    end_date,
):
    """Summarize evaluated observations within selected dates."""

    expected_hours = validate_forecast_period(
        start_date,
        end_date,
    )

    validated = validate_building_anomalies(
        hourly,
        building_id,
        site_id,
        start_date,
        end_date,
    )

    if not isinstance(events, pd.DataFrame):
        raise TypeError("Events must be a DataFrame.")

    if not events.empty:

        if not events["building_id"].eq(
            building_id
        ).all():
            raise ValueError("Event building mismatch.")

        if not events["site_id"].eq(site_id).all():
            raise ValueError("Event site mismatch.")

    kpis = calculate_anomaly_kpis(
        validated,
        events,
    )

    available_hours = len(validated)

    summary = {
        "building_id": building_id,
        "site_id": site_id,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "expected_hours": expected_hours,
        "available_hours": available_hours,
        "missing_hours": expected_hours - available_hours,
        "anomaly_coverage_pct":
            available_hours / expected_hours * 100,
        "anomaly_evaluation_available":
            available_hours > 0,
        "normal_records": None,
        "warning_records": None,
        "high_records": None,
        "critical_records": None,
        "anomaly_records": None,
        "anomaly_rate_pct": None,
        "critical_rate_pct": None,
        "above_expected_records": None,
        "below_expected_records": None,
        "absolute_anomaly_deviation_kwh": None,
        "overlapping_event_count": (
            len(events)
            if available_hours > 0 or not events.empty
            else None
        ),
        "severity_distribution": {
            level: None for level in SEVERITY_LEVELS
        },
        "assessment_scope":
            "Selected Historical Test Period",
    }

    if validated.empty:
        return summary

    candidates = validated.loc[
        validated["is_anomaly"]
    ]

    distribution = {
        level: int(
            validated["severity"].eq(level).sum()
        )
        for level in SEVERITY_LEVELS
    }

    summary.update({
        "normal_records": kpis["normal_records"],
        "warning_records": kpis["warning_records"],
        "high_records": kpis["high_records"],
        "critical_records": kpis["critical_records"],
        "anomaly_records": kpis["anomaly_records"],
        "anomaly_rate_pct": kpis["anomaly_rate_pct"],
        "critical_rate_pct":
            kpis["critical_records"]
            / available_hours * 100,
        "above_expected_records": int(
            candidates["deviation_direction"]
            .eq("Above Expected").sum()
        ),
        "below_expected_records": int(
            candidates["deviation_direction"]
            .eq("Below Expected").sum()
        ),
        "absolute_anomaly_deviation_kwh": float(
            candidates["absolute_residual_kwh"].sum()
        ),
        "severity_distribution": distribution,
    })

    return summary


# ============================================================
# BUILDING ANOMALY SERVICE
# ============================================================

def get_building_anomaly_analysis(
    detail,
    start_date,
    end_date,
):
    """Retrieve existing anomaly results for one building."""

    validate_forecast_period(
        start_date,
        end_date,
    )

    building_id = detail["building_id"]
    site_id = detail["profile"]["site_id"]

    hourly = load_hourly_anomalies(
        site_id=site_id,
        building_ids=[building_id],
        start_date=start_date,
        end_date=end_date,
    )

    events = load_anomaly_events(
        site_id=site_id,
        building_ids=[building_id],
        start_date=start_date,
        end_date=end_date,
    )

    hourly = validate_building_anomalies(
        hourly,
        building_id,
        site_id,
        start_date,
        end_date,
    )

    summary = calculate_building_anomaly_summary(
        hourly,
        events,
        building_id,
        site_id,
        start_date,
        end_date,
    )

    return {
        "building_id": building_id,
        "site_id": site_id,
        "hourly": hourly,
        "events": events,
        "summary": summary,
    }
