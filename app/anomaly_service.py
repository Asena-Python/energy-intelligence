"""
Energy Intelligence
Historical Anomaly Detection Service
"""

from pathlib import Path

import pandas as pd
import streamlit as st


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANOMALY_RESULTS_DIR = (
    PROJECT_ROOT / "data" / "processed" / "anomaly_results"
)

ANOMALY_EVENTS_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "anomaly_final" / "anomaly_events.parquet"
)


# ============================================================
# HOURLY ANOMALY DATA LOADER
# ============================================================

@st.cache_data(show_spinner=False, max_entries=4)
def load_hourly_anomalies(
    site_id,
    building_ids,
    start_date,
    end_date
):

    start = pd.Timestamp(start_date).normalize()
    end = (
        pd.Timestamp(end_date).normalize()
        + pd.Timedelta(days=1)
    )

    if not building_ids:
        return pd.DataFrame()

    if site_id == "All Sites":
        files = sorted(
            ANOMALY_RESULTS_DIR.glob("*.parquet")
        )
    else:
        files = [
            ANOMALY_RESULTS_DIR / f"{site_id}.parquet"
        ]

    if not files:
        raise FileNotFoundError(
            "Anomaly result files not found."
        )

    frames = []

    for file_path in files:

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        data = pd.read_parquet(
            file_path,
            filters=[
                ("building_id", "in", list(building_ids)),
                ("timestamp", ">=", start),
                ("timestamp", "<", end),
                ("split", "==", "test")
            ]
        )

        if not data.empty:
            frames.append(data)

    if not frames:
        return pd.DataFrame()

    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["building_id", "timestamp"])
        .reset_index(drop=True)
    )


# ============================================================
# ANOMALY EVENT LOADER
# ============================================================

@st.cache_data(show_spinner=False, max_entries=16)
def load_anomaly_events(
    site_id,
    building_ids,
    start_date,
    end_date
):

    start = pd.Timestamp(start_date).normalize()
    end = (
        pd.Timestamp(end_date).normalize()
        + pd.Timedelta(days=1)
    )

    if not building_ids:
        return pd.DataFrame()

    filters = [
        ("building_id", "in", list(building_ids)),
        ("event_start", "<", end),
        ("event_end", ">=", start)
    ]

    if site_id != "All Sites":
        filters.append(
            ("site_id", "==", site_id)
        )

    events = pd.read_parquet(
        ANOMALY_EVENTS_PATH,
        filters=filters
    )

    return (
        events
        .sort_values("event_start")
        .reset_index(drop=True)
    )


# ============================================================
# ANOMALY KPI CALCULATION
# ============================================================

def calculate_anomaly_kpis(hourly_data, events):

    total_records = len(hourly_data)

    if total_records == 0:
        return {
            "total_records": 0,
            "normal_records": 0,
            "warning_records": 0,
            "high_records": 0,
            "critical_records": 0,
            "anomaly_records": 0,
            "anomaly_rate_pct": None,
            "anomaly_events": len(events),
            "evaluated_buildings": 0
        }

    severity = hourly_data["severity"]

    anomaly_records = int(
        hourly_data["is_anomaly"].sum()
    )

    return {
        "total_records": total_records,

        "normal_records":
            int(severity.eq("Normal").sum()),

        "warning_records":
            int(severity.eq("Warning").sum()),

        "high_records":
            int(severity.eq("High").sum()),

        "critical_records":
            int(severity.eq("Critical").sum()),

        "anomaly_records": anomaly_records,

        "anomaly_rate_pct":
            anomaly_records / total_records * 100,

        "anomaly_events": len(events),

        "evaluated_buildings":
            hourly_data["building_id"].nunique()
    }