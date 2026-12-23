"""Building-level anomaly event visualization."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.building_detail_components import (
    format_building_value,
)

from app.building_event_service import (
    get_building_event_analysis,
)

from app.chart_config import (
    PLOTLY_CONFIG,
    SEVERITY_COLORS,
    apply_chart_style,
)


# ============================================================
# EVENT TIMELINE
# ============================================================

def create_building_event_timeline(events):
    """Visualize event durations within the selected period."""

    if events.empty:
        return None

    figure = go.Figure()

    for severity in ["High", "Critical"]:

        selected = events.loc[
            events["selected_event_severity"].eq(severity)
        ]

        if selected.empty:
            continue

        figure.add_trace(
            go.Bar(
                x=(
                    selected["selected_duration_hours"]
                    * 3600000
                ).astype(float).tolist(),
                y=selected["event_id"].astype(str).tolist(),
                base=pd.to_datetime(
                    selected["selected_event_start"]
                ).dt.strftime("%Y-%m-%dT%H:%M:%S").tolist(),
                orientation="h",
                name=severity,
                marker=dict(
                    color=SEVERITY_COLORS[severity],
                    line=dict(width=0),
                ),
                customdata=selected[
                    [
                        "selected_duration_hours",
                        "duration_hours",
                        "selected_absolute_deviation_kwh",
                        "deviation_direction",
                    ]
                ].to_numpy(),
                hovertemplate=(
                    "Event: %{y}<br>"
                    "Selected duration: %{customdata[0]} h<br>"
                    "Original duration: %{customdata[1]} h<br>"
                    "Absolute deviation: "
                    "%{customdata[2]:,.2f} kWh<br>"
                    "Direction: %{customdata[3]}"
                    "<extra>%{fullData.name}</extra>"
                ),
            )
        )

    apply_chart_style(figure)

    figure.update_layout(
        title="Anomaly Event Timeline",
        height=min(1000, max(380, len(events) * 22)),
        barmode="overlay",
        xaxis_title="Local Timestamp",
        yaxis_title="Event ID",
        showlegend=True,
    )

    figure.update_xaxes(type="date")

    figure.update_yaxes(
        type="category",
        autorange="reversed",
        categoryorder="array",
        categoryarray=events["event_id"].astype(str).tolist(),
    )

    return figure


# ============================================================
# EVENT DURATION DISTRIBUTION
# ============================================================

def create_building_event_duration_chart(events):
    """Compare original and selected-period event durations."""

    if events.empty:
        return None

    categories = [
        "1 hour",
        "2-5 hours",
        "6-23 hours",
        "24+ hours",
    ]

    def count_durations(values):

        return [
            int(values.eq(1).sum()),
            int(values.between(2, 5).sum()),
            int(values.between(6, 23).sum()),
            int(values.ge(24).sum()),
        ]

    figure = go.Figure()

    figure.add_trace(
        go.Bar(
            x=categories,
            y=count_durations(events["duration_hours"]),
            name="Original Duration",
            marker_color="#60A5FA",
        )
    )

    figure.add_trace(
        go.Bar(
            x=categories,
            y=count_durations(
                events["selected_duration_hours"]
            ),
            name="Selected Period Duration",
            marker_color="#38D9A9",
        )
    )

    apply_chart_style(figure)

    figure.update_layout(
        title="Event Duration Distribution",
        height=360,
        barmode="group",
        xaxis_title="Duration Category",
        yaxis_title="Event Count",
        showlegend=True,
    )

    figure.update_yaxes(
        rangemode="tozero",
        dtick=1,
    )

    return figure


# ============================================================
# EVENT KPI COMPONENT
# ============================================================

def render_building_event_kpis(summary):
    """Display original and selected-period event indicators."""

    metrics = [
        ("Overlapping Events", "event_count", 0, ""),
        (
            "Selected Critical Events",
            "selected_critical_event_count",
            0,
            "",
        ),
        (
            "Original Persistent Events",
            "persistent_event_count",
            0,
            "",
        ),
        (
            "Selected Persistent Events",
            "selected_persistent_event_count",
            0,
            "",
        ),
        (
            "Maximum Original Duration",
            "maximum_original_duration_hours",
            0,
            " h",
        ),
        (
            "Maximum Selected Duration",
            "maximum_selected_duration_hours",
            0,
            " h",
        ),
        (
            "Average Selected Duration",
            "average_selected_duration_hours",
            2,
            " h",
        ),
        (
            "Selected Absolute Deviation",
            "selected_absolute_deviation_kwh",
            2,
            " kWh",
        ),
    ]

    columns = st.columns(4)

    for index, (label, key, decimals, suffix) in enumerate(
        metrics
    ):

        with columns[index % 4]:

            st.metric(
                label,
                format_building_value(
                    summary[key],
                    decimals=decimals,
                    suffix=suffix,
                ),
                border=True,
            )

    st.caption(
        "Persistent events are defined as events "
        "lasting at least 24 consecutive hours."
    )

    boundary_count = summary[
        "boundary_crossing_event_count"
    ]

    if boundary_count is not None and boundary_count > 0:

        st.info(
            f"{boundary_count:,} event(s) extend beyond "
            "the selected date boundaries. Original event "
            "durations and selected-period durations "
            "are reported separately."
        )

    st.caption(
        "Absolute energy deviation is not confirmed "
        "energy loss or potential energy savings."
    )


# ============================================================
# EVENT RECORDS
# ============================================================

def render_building_event_records(events):
    """Display original and selected-period event information."""

    if events.empty:
        return events.copy()

    columns = [
        "event_id",
        "event_severity",
        "selected_event_severity",
        "deviation_direction",
        "event_start",
        "event_end",
        "duration_hours",
        "selected_event_start",
        "selected_event_end",
        "selected_duration_hours",
        "selected_high_hours",
        "selected_critical_hours",
        "cumulative_absolute_deviation_kwh",
        "selected_absolute_deviation_kwh",
        "event_crosses_date_boundary",
    ]

    display_data = events[columns].copy()

    st.dataframe(
        display_data,
        hide_index=True,
        width="stretch",
        column_config={
            "event_id": "Event ID",
            "event_severity": "Original Severity",
            "selected_event_severity": "Selected Severity",
            "deviation_direction": "Direction",
            "event_start": "Original Start",
            "event_end": "Original End",
            "duration_hours": "Original Duration (h)",
            "selected_event_start": "Selected Start",
            "selected_event_end": "Selected End",
            "selected_duration_hours": "Selected Duration (h)",
            "selected_high_hours": "Selected High Hours",
            "selected_critical_hours": "Selected Critical Hours",
            "cumulative_absolute_deviation_kwh":
                "Original Absolute Deviation (kWh)",
            "selected_absolute_deviation_kwh":
                "Selected Absolute Deviation (kWh)",
            "event_crosses_date_boundary":
                "Crosses Selected Date Boundary",
        },
    )

    return display_data


# ============================================================
# INTEGRATED EVENT COMPONENT
# ============================================================

def render_building_event_analysis(
    detail,
    start_date,
    end_date,
    anomaly_result=None,
):
    """Render building-level historical event analytics."""

    st.header("Building Anomaly Events")

    st.caption(
        f'{detail["building_id"]} | '
        f'{start_date:%d %b %Y} - '
        f'{end_date:%d %b %Y}'
    )

    with st.spinner("Loading anomaly event analysis..."):

        result = get_building_event_analysis(
            detail,
            start_date,
            end_date,
            anomaly_result=anomaly_result,
        )

    events = result["events"]
    summary = result["summary"]

    render_building_event_kpis(summary)

    if not summary["event_evaluation_available"]:

        st.info(
            "Anomaly event evaluation is unavailable. "
            "Unavailable evaluation does not indicate low risk."
        )

        return result

    if events.empty:

        st.info(
            "No anomaly events were identified "
            "within the evaluated observations."
        )

        return result

    timeline_tab, duration_tab, records_tab = st.tabs([
        "Event Timeline",
        "Duration Analysis",
        "Event Records",
    ])

    with timeline_tab:

        st.plotly_chart(
            create_building_event_timeline(events),
            width="stretch",
            config=PLOTLY_CONFIG,
            key="building_detail_event_timeline",
        )

        st.caption(
            "The timeline displays only the portions "
            "of events within the selected date range."
        )

    with duration_tab:

        st.plotly_chart(
            create_building_event_duration_chart(events),
            width="stretch",
            config=PLOTLY_CONFIG,
            key="building_detail_event_duration",
        )

        st.caption(
            "Original and selected-period event durations "
            "are compared without changing event identities."
        )

    with records_tab:

        render_building_event_records(events)

    st.caption(
        "Anomaly events require engineering verification "
        "before confirming equipment faults or corrective actions."
    )

    return result
