"""Integrated building-level operational analytics."""

import streamlit as st

from app.building_forecast_service import (
    validate_forecast_period,
)

from app.building_forecast_components import (
    render_building_forecast,
)

from app.building_anomaly_components import (
    render_building_anomaly_analysis,
)

from app.building_event_components import (
    render_building_event_analysis,
)


def render_building_operational_analysis(
    detail,
    start_date,
    end_date,
):
    """Render forecasting, anomaly and event analytics."""

    expected_hours = validate_forecast_period(
        start_date,
        end_date,
    )

    building_id = detail["building_id"]
    site_id = detail["profile"]["site_id"]

    st.header("Building Operational Analysis")

    st.caption(
        f"{building_id} | {site_id} | "
        f"{start_date:%d %b %Y} - "
        f"{end_date:%d %b %Y}"
    )

    st.caption(
        f"Selected historical test period: "
        f"{expected_hours:,} expected hourly observations."
    )

    forecast_tab, anomaly_tab, event_tab = st.tabs([
        "Energy Forecasting",
        "Anomaly Analysis",
        "Anomaly Events",
    ])

    with forecast_tab:

        forecast_result = render_building_forecast(
            detail,
            start_date,
            end_date,
        )

    with anomaly_tab:

        anomaly_result = render_building_anomaly_analysis(
            detail,
            start_date,
            end_date,
        )

    with event_tab:

        event_result = render_building_event_analysis(
            detail,
            start_date,
            end_date,
            anomaly_result=anomaly_result,
        )

    st.caption(
        "Operational indicators reflect the selected "
        "historical test period. Historical energy benchmarks "
        "and composite inspection risk scores remain unchanged."
    )

    st.caption(
        "Forecast deviations and anomaly events require "
        "engineering verification before confirming faults."
    )

    return {
        "building_id": building_id,
        "site_id": site_id,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "expected_hours": expected_hours,
        "forecast": forecast_result,
        "anomaly": anomaly_result,
        "events": event_result,
    }
