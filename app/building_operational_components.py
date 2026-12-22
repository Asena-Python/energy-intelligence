"""Integrated building-level operational analytics."""

import streamlit as st

from app.export_components import render_csv_download
from app.operational_export_service import (
    create_forecast_export,
    create_anomaly_export,
    create_event_export,
)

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

    with st.expander("Export Operational Analysis"):

        st.caption(
            "Download records for the selected building "
            "and operational date range."
        )

        forecast_payload = create_forecast_export(
            forecast_result,
            start_date,
            end_date,
        )

        hourly_payload = create_anomaly_export(
            anomaly_result,
            start_date,
            end_date,
        )

        anomaly_payload = create_anomaly_export(
            anomaly_result,
            start_date,
            end_date,
            anomalies_only=True,
        )

        event_payload = create_event_export(
            event_result,
            start_date,
            end_date,
        )

        col1, col2 = st.columns(2)

        with col1:

            render_csv_download(
                payload=forecast_payload,
                label="Download Energy Forecast CSV",
                key="download_detail_forecast",
            )

            render_csv_download(
                payload=anomaly_payload,
                label="Download Anomaly Records CSV",
                key="download_detail_anomaly_records",
            )

        with col2:

            render_csv_download(
                payload=hourly_payload,
                label="Download Hourly Anomaly Evaluation CSV",
                key="download_detail_hourly_anomalies",
            )

            render_csv_download(
                payload=event_payload,
                label="Download Anomaly Events CSV",
                key="download_detail_anomaly_events",
            )

        st.caption(
            "Anomaly deviations represent differences "
            "from expected consumption, not confirmed "
            "energy losses or savings."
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
