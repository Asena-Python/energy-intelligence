"""Building-level historical anomaly visualization."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.building_detail_components import (
    format_building_value,
)

from app.building_anomaly_service import (
    SEVERITY_LEVELS,
    get_building_anomaly_analysis,
)

from app.building_forecast_components import (
    create_building_forecast_chart,
)

from app.chart_config import (
    PLOTLY_CONFIG,
    SEVERITY_COLORS,
    apply_chart_style,
)


# ============================================================
# ANOMALY TIMELINE
# ============================================================

def create_building_anomaly_timeline(hourly):
    """Display stored anomaly candidates on consumption curves."""

    if hourly.empty:
        return None

    figure = create_building_forecast_chart(hourly)

    for severity in ["Warning", "High", "Critical"]:

        selected = hourly.loc[
            hourly["severity"].eq(severity)
        ]

        if selected.empty:
            continue

        figure.add_trace(
            go.Scatter(
                x=selected["timestamp"],
                y=selected["actual_kwh"],
                mode="markers",
                name=severity,
                marker=dict(
                    color=SEVERITY_COLORS[severity],
                    size=6 if severity == "Warning" else 9,
                    symbol=(
                        "diamond"
                        if severity == "Critical"
                        else "circle"
                    ),
                ),
                customdata=selected[
                    [
                        "predicted_kwh",
                        "residual_kwh",
                        "deviation_direction",
                    ]
                ].to_numpy(),
                hovertemplate=(
                    "%{x}<br>"
                    "Actual: %{y:,.4f} kWh<br>"
                    "Predicted: %{customdata[0]:,.4f} kWh<br>"
                    "Residual: %{customdata[1]:,.4f} kWh<br>"
                    "Direction: %{customdata[2]}"
                    "<extra>%{fullData.name}</extra>"
                ),
            )
        )

    figure.update_layout(
        title="Anomaly Detection Timeline",
        height=460,
    )

    return figure


# ============================================================
# SEVERITY DISTRIBUTION
# ============================================================

def create_building_severity_chart(summary):
    """Visualize the distribution of evaluated observations."""

    if not summary["anomaly_evaluation_available"]:
        return None

    distribution = summary["severity_distribution"]

    values = [
        distribution[level]
        for level in SEVERITY_LEVELS
    ]

    figure = go.Figure(
        go.Bar(
            x=list(SEVERITY_LEVELS),
            y=values,
            marker_color=[
                SEVERITY_COLORS[level]
                for level in SEVERITY_LEVELS
            ],
            text=values,
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "%{x}: %{y:,} records"
                "<extra></extra>"
            ),
        )
    )

    apply_chart_style(figure)

    figure.update_layout(
        title="Anomaly Severity Distribution",
        height=350,
        showlegend=False,
        xaxis_title=None,
        yaxis_title="Hourly Records",
    )

    figure.update_yaxes(
        range=[0, max(max(values) * 1.2, 1)]
    )

    return figure


# ============================================================
# ANOMALY DIRECTION DISTRIBUTION
# ============================================================

def create_building_anomaly_direction_chart(summary):
    """Compare above-expected and below-expected anomalies."""

    if not summary["anomaly_evaluation_available"]:
        return None

    if summary["anomaly_records"] == 0:
        return None

    labels = [
        "Above Expected",
        "Below Expected",
    ]

    values = [
        summary["above_expected_records"],
        summary["below_expected_records"],
    ]

    figure = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=[
                "#F97316",
                "#60A5FA",
            ],
            text=values,
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "%{x}: %{y:,} records"
                "<extra></extra>"
            ),
        )
    )

    apply_chart_style(figure)

    figure.update_layout(
        title="Anomaly Direction Distribution",
        height=350,
        showlegend=False,
        xaxis_title=None,
        yaxis_title="Anomaly Records",
    )

    figure.update_yaxes(
        range=[0, max(max(values) * 1.2, 1)]
    )

    return figure


# ============================================================
# ANOMALY KPI COMPONENT
# ============================================================

def render_building_anomaly_kpis(summary):
    """Display selected-period anomaly indicators."""

    metrics = [
        (
            "Anomaly Records",
            "anomaly_records",
            0,
            "",
        ),
        (
            "Anomaly Rate",
            "anomaly_rate_pct",
            2,
            "%",
        ),
        (
            "Critical Anomalies",
            "critical_records",
            0,
            "",
        ),
        (
            "Critical Anomaly Rate",
            "critical_rate_pct",
            2,
            "%",
        ),
        (
            "Above Expected",
            "above_expected_records",
            0,
            "",
        ),
        (
            "Below Expected",
            "below_expected_records",
            0,
            "",
        ),
        (
            "Absolute Anomaly Deviation",
            "absolute_anomaly_deviation_kwh",
            2,
            " kWh",
        ),
        (
            "Anomaly Data Coverage",
            "anomaly_coverage_pct",
            2,
            "%",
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

    st.progress(
        summary["anomaly_coverage_pct"] / 100,
        text=(
            f'{summary["available_hours"]:,} / '
            f'{summary["expected_hours"]:,} '
            "hourly observations evaluated"
        ),
    )

    if summary["missing_hours"] > 0:

        st.info(
            f'{summary["missing_hours"]:,} expected hourly '
            "observations are unavailable for anomaly evaluation."
        )

    st.caption(
        "Only High and Critical observations are counted "
        "as anomaly candidates."
    )

    st.caption(
        "Absolute anomaly deviation is not confirmed "
        "energy loss or potential energy savings."
    )


# ============================================================
# ANOMALY RECORD TABLE
# ============================================================

def render_building_anomaly_records(hourly):
    """Display detailed High and Critical anomaly records."""

    candidates = hourly.loc[
        hourly["is_anomaly"]
    ].copy()

    if candidates.empty:

        st.info(
            "No High or Critical anomaly candidates "
            "were identified in the selected observations."
        )

        return candidates

    columns = [
        "timestamp",
        "severity",
        "deviation_direction",
        "actual_kwh",
        "predicted_kwh",
        "residual_kwh",
        "absolute_residual_kwh",
        "high_threshold_kwh",
        "critical_threshold_kwh",
        "calibration_confidence",
        "critical_threshold_low_support",
    ]

    display_data = candidates[columns].copy()

    st.dataframe(
        display_data,
        hide_index=True,
        width="stretch",
        column_config={
            "timestamp": st.column_config.DatetimeColumn(
                "Local Timestamp",
                format="YYYY-MM-DD HH:mm",
            ),
            "severity": "Severity",
            "deviation_direction": "Deviation Direction",
            "actual_kwh": "Actual (kWh)",
            "predicted_kwh": "Predicted (kWh)",
            "residual_kwh": "Residual (kWh)",
            "absolute_residual_kwh": "Absolute Error (kWh)",
            "high_threshold_kwh": "High Threshold (kWh)",
            "critical_threshold_kwh": "Critical Threshold (kWh)",
            "calibration_confidence": "Calibration Confidence",
            "critical_threshold_low_support":
                "Limited Critical Threshold Support",
        },
    )

    return candidates


# ============================================================
# INTEGRATED ANOMALY COMPONENT
# ============================================================

def render_building_anomaly_analysis(
    detail,
    start_date,
    end_date,
):
    """Render historical anomaly analytics for one building."""

    st.header("Building Anomaly Analysis")

    st.caption(
        f'{detail["building_id"]} | '
        f'{start_date:%d %b %Y} - '
        f'{end_date:%d %b %Y}'
    )

    st.caption("Selected historical test period")

    with st.spinner("Loading building anomaly analysis..."):

        result = get_building_anomaly_analysis(
            detail,
            start_date,
            end_date,
        )

    hourly = result["hourly"]
    summary = result["summary"]

    render_building_anomaly_kpis(summary)

    if not summary["anomaly_evaluation_available"]:

        st.info(
            "No evaluated anomaly observations are available. "
            "Unavailable evaluation does not indicate low risk."
        )

        return result

    timeline_tab, distribution_tab, records_tab = st.tabs([
        "Anomaly Timeline",
        "Severity & Direction",
        "Anomaly Records",
    ])

    with timeline_tab:

        st.plotly_chart(
            create_building_anomaly_timeline(hourly),
            width="stretch",
            config=PLOTLY_CONFIG,
            key="building_detail_anomaly_timeline",
        )

        st.caption(
            "The timeline uses stored historical predictions "
            "and calibrated anomaly classifications."
        )

    with distribution_tab:

        col1, col2 = st.columns(2)

        with col1:

            st.plotly_chart(
                create_building_severity_chart(summary),
                width="stretch",
                config=PLOTLY_CONFIG,
                key="building_detail_severity_chart",
            )

        with col2:

            direction_chart = (
                create_building_anomaly_direction_chart(summary)
            )

            if direction_chart is None:

                st.info(
                    "No anomaly candidates are available "
                    "for direction analysis."
                )

            else:

                st.plotly_chart(
                    direction_chart,
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    key="building_detail_anomaly_direction",
                )

    with records_tab:

        render_building_anomaly_records(hourly)

    if hourly["critical_threshold_low_support"].any():

        st.warning(
            "Critical threshold calibration has limited "
            "tail support. Engineering verification is required."
        )

    st.caption(
        "Anomaly candidates are statistical screening results, "
        "not confirmed equipment faults."
    )

    return result
