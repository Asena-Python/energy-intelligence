import streamlit as st

from app.anomaly_components import render_anomaly_visualizations

from app.anomaly_service import (
    load_hourly_anomalies,
    load_anomaly_events,
    calculate_anomaly_kpis
)


def render():

    st.title("Anomaly Detection")

    st.caption(
        "Electricity Consumption Anomaly Monitoring"
    )

    filters = st.session_state.get("filter_context", {})

    site_id = filters.get("site", "All Sites")
    building_ids = filters.get("building_ids", [])
    start_date = filters.get("start_date")
    end_date = filters.get("end_date")

    if not building_ids:
        st.warning("No buildings match the selected filters.")
        return

    st.caption(
        f"Selected Period: {start_date} — {end_date}"
    )

    # ========================================================
    # ANOMALY DATA INTEGRATION
    # ========================================================

    try:
        with st.spinner("Loading anomaly detection results..."):

            hourly_data = load_hourly_anomalies(
                site_id=site_id,
                building_ids=building_ids,
                start_date=start_date,
                end_date=end_date
            )

            events = load_anomaly_events(
                site_id=site_id,
                building_ids=building_ids,
                start_date=start_date,
                end_date=end_date
            )

            kpis = calculate_anomaly_kpis(
                hourly_data,
                events
            )

    except Exception as error:
        st.error(f"Anomaly results could not be loaded: {error}")
        return

    if hourly_data.empty:
        st.warning(
            "No evaluated anomaly records are available "
            "for the selected buildings and period."
        )
        return

    st.success("Anomaly detection results loaded successfully.")

    # ========================================================
    # ANOMALY KPIs
    # ========================================================

    st.subheader("Anomaly Monitoring Summary")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Anomaly Candidates",
        f"{kpis['anomaly_records']:,}",
        border=True
    )

    rate = kpis["anomaly_rate_pct"]

    col2.metric(
        "Anomaly Rate",
        f"{rate:.2f}%" if rate is not None else "N/A",
        border=True
    )

    col3.metric(
        "Critical Anomalies",
        f"{kpis['critical_records']:,}",
        border=True
    )

    col4.metric(
        "Anomaly Events",
        f"{kpis['anomaly_events']:,}",
        border=True
    )

    st.caption(
        f"Evaluated Buildings: {kpis['evaluated_buildings']:,} "
        f"| Selected Buildings: {len(building_ids):,} "
        f"| Evaluated Hourly Records: {kpis['total_records']:,}"
    )

    st.divider()

    # ========================================================
    # SEVERITY DISTRIBUTION
    # ========================================================

    st.subheader("Anomaly Severity Distribution")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "🟢 Normal",
        f"{kpis['normal_records']:,}",
        border=True
    )

    col2.metric(
        "🟡 Warning",
        f"{kpis['warning_records']:,}",
        border=True
    )

    col3.metric(
        "🟠 High",
        f"{kpis['high_records']:,}",
        border=True
    )

    col4.metric(
        "🔴 Critical",
        f"{kpis['critical_records']:,}",
        border=True
    )

    st.caption(
        "High and Critical records are classified "
        "as anomaly candidates."
    )

    st.divider()

    # ========================================================
    # HOURLY ANOMALY RESULTS
    # ========================================================

    render_anomaly_visualizations(
        hourly_data,
        events
    )

    st.subheader("Detected Consumption Anomalies")

    anomaly_records = hourly_data.loc[
        hourly_data["is_anomaly"]
    ].copy()

    if anomaly_records.empty:

        st.info(
            "No anomaly candidates detected "
            "for the selected period."
        )

    else:

        display_columns = [
            "timestamp",
            "building_id",
            "actual_kwh",
            "predicted_kwh",
            "residual_kwh",
            "severity",
            "deviation_direction",
            "threshold_ratio"
        ]

        st.dataframe(
            anomaly_records[display_columns]
            .sort_values(
                ["timestamp", "building_id"],
                ascending=[False, True]
            )
            .head(5000),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            f"Displaying up to 5,000 of "
            f"{len(anomaly_records):,} anomaly records."
        )

    st.divider()

    # ========================================================
    # ANOMALY EVENTS
    # ========================================================

    st.subheader("Anomaly Events")

    if events.empty:

        st.info(
            "No anomaly events found "
            "for the selected period."
        )

    else:

        event_columns = [
            "event_id",
            "building_id",
            "event_start",
            "event_end",
            "duration_hours",
            "event_severity",
            "deviation_direction",
            "cumulative_absolute_deviation_kwh"
        ]

        st.dataframe(
            events[event_columns]
            .sort_values("event_start", ascending=False)
            .head(5000),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            f"Displaying up to 5,000 of "
            f"{len(events):,} overlapping anomaly events. "
            "Original event durations are preserved."
        )

    st.warning(
        "Detected anomalies represent statistical deviations "
        "from expected electricity consumption. "
        "They are not confirmed equipment failures."
    )