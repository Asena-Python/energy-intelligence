import numpy as np
import pandas as pd
import plotly.graph_objects as go

from app.anomaly_charts import SEVERITY_COLORS


# ========================================================
# ANOMALY EVENT TIMELINE
# ========================================================

def create_anomaly_event_timeline(
    events,
    max_events=30
):
    """Visualize the highest-priority detected anomaly events."""

    required_columns = {
        "event_id",
        "building_id",
        "event_start",
        "event_end",
        "duration_hours",
        "event_severity",
        "deviation_direction",
        "cumulative_absolute_deviation_kwh"
    }

    missing_columns = required_columns.difference(
        events.columns
    )

    if missing_columns:
        raise ValueError(
            f"Missing event columns: {sorted(missing_columns)}"
        )

    if events.empty:
        raise ValueError("No anomaly events available.")

    if (
        isinstance(max_events, bool)
        or not isinstance(max_events, int)
        or max_events < 1
    ):
        raise ValueError("max_events must be a positive integer.")

    chart_data = events.copy()

    # ========================================================
    # EVENT DATA VALIDATION
    # ========================================================

    chart_data["event_start"] = pd.to_datetime(
        chart_data["event_start"]
    )

    chart_data["event_end"] = pd.to_datetime(
        chart_data["event_end"]
    )

    if chart_data[
        ["event_start", "event_end"]
    ].isna().any().any():
        raise ValueError("Invalid event timestamps detected.")

    if (
        chart_data["event_end"]
        < chart_data["event_start"]
    ).any():
        raise ValueError("Invalid event time order.")

    if chart_data["event_id"].isna().any():
        raise ValueError("Missing event identifiers detected.")

    if chart_data["event_id"].duplicated().any():
        raise ValueError("Duplicate event identifiers detected.")

    if not chart_data["event_severity"].isin(
        ["High", "Critical"]
    ).all():
        raise ValueError("Invalid event severity detected.")

    chart_data["duration_hours"] = pd.to_numeric(
        chart_data["duration_hours"],
        errors="coerce"
    )

    if (
        not np.isfinite(
            chart_data["duration_hours"]
        ).all()
        or
        (chart_data["duration_hours"] <= 0).any()
    ):
        raise ValueError("Invalid event duration detected.")

    chart_data[
        "cumulative_absolute_deviation_kwh"
    ] = pd.to_numeric(
        chart_data["cumulative_absolute_deviation_kwh"],
        errors="coerce"
    )

    deviation = chart_data[
        "cumulative_absolute_deviation_kwh"
    ]

    if (
        not np.isfinite(deviation).all()
        or (deviation < 0).any()
    ):
        raise ValueError("Invalid event deviation detected.")

    # Event end represents the last anomalous hourly record.
    # Add one hour to include the final measurement interval.

    chart_data["event_end_exclusive"] = (
        chart_data["event_end"]
        + pd.Timedelta(hours=1)
    )

    calculated_duration = (
        chart_data["event_end_exclusive"]
        - chart_data["event_start"]
    ).dt.total_seconds() / 3600

    if not np.allclose(
        calculated_duration,
        chart_data["duration_hours"]
    ):
        raise ValueError(
            "Event duration is inconsistent with timestamps."
        )

    total_events = len(chart_data)

    # ========================================================
    # EVENT DISPLAY PRIORITIZATION
    # ========================================================

    chart_data["severity_priority"] = (
        chart_data["event_severity"]
        .map({
            "Critical": 2,
            "High": 1
        })
    )

    chart_data = (
        chart_data
        .sort_values(
            [
                "severity_priority",
                "duration_hours",
                "cumulative_absolute_deviation_kwh",
                "event_start",
                "event_id"
            ],
            ascending=[
                False,
                False,
                False,
                True,
                True
            ]
        )
        .head(max_events)
        .copy()
    )

    chart_data = chart_data.sort_values(
        ["event_start", "event_id"]
    )

    chart_data["event_label"] = (
        chart_data["building_id"].astype(str)
        + " | "
        + chart_data["event_id"].astype(str)
    )

    chart_data["duration_ms"] = (
        chart_data["duration_hours"]
        * 3600
        * 1000
    )

    # ========================================================
    # INTERACTIVE EVENT TIMELINE
    # ========================================================

    fig = go.Figure()

    for severity in ["High", "Critical"]:

        severity_data = chart_data[
            chart_data["event_severity"] == severity
        ]

        if severity_data.empty:
            continue

        custom_data = severity_data[
            [
                "event_id",
                "building_id",
                "event_start",
                "event_end",
                "duration_hours",
                "deviation_direction",
                "cumulative_absolute_deviation_kwh"
            ]
        ].copy()

        custom_data["event_start"] = (
            custom_data["event_start"]
            .dt.strftime("%d %b %Y %H:%M")
        )

        custom_data["event_end"] = (
            custom_data["event_end"]
            .dt.strftime("%d %b %Y %H:%M")
        )

        fig.add_trace(
            go.Bar(
                x=severity_data["duration_ms"].astype(float).tolist(),
                y=severity_data["event_label"].astype(str).tolist(),
                base=severity_data["event_start"].dt.strftime("%Y-%m-%dT%H:%M:%S").tolist(),
                orientation="h",
                name=severity,
                marker=dict(
                    color=SEVERITY_COLORS[severity],
                    line=dict(
                        color=SEVERITY_COLORS[severity],
                        width=0
                    )
                ),
                customdata=custom_data.to_numpy(),
                hovertemplate=(
                    "Event: %{customdata[0]}<br>"
                    "Building: %{customdata[1]}<br>"
                    "Start: %{customdata[2]}<br>"
                    "Last Anomalous Hour: "
                    "%{customdata[3]}<br>"
                    "Duration: %{customdata[4]:,.1f} h<br>"
                    "Direction: %{customdata[5]}<br>"
                    "Absolute Deviation: "
                    "%{customdata[6]:,.3f} kWh"
                    "<extra>%{fullData.name}</extra>"
                )
            )
        )

    fig.update_layout(
        title=(
            "Anomaly Event Timeline"
            f" ({len(chart_data):,} of {total_events:,} Events)"
        ),
        template="plotly_dark",
        paper_bgcolor="#172233",
        plot_bgcolor="#172233",
        font=dict(color="#F1F5F9"),
        height=max(
            350,
            180 + len(chart_data) * 28
        ),
        barmode="overlay",
        bargap=0.35,
        hovermode="closest",
        dragmode="zoom",
        xaxis_title="Date & Time (Local Time)",
        yaxis_title="Anomaly Event",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        margin=dict(
            l=60,
            r=30,
            t=100,
            b=60
        ),
        meta={
            "total_events": total_events,
            "displayed_events": len(chart_data),
            "omitted_events": (
                total_events - len(chart_data)
            ),
            "max_events": max_events,
            "selection_policy": (
                "Severity, duration, absolute deviation"
            )
        }
    )

    fig.update_xaxes(
        type="date",
        showgrid=True,
        gridcolor="rgba(148,163,184,0.12)"
    )

    fig.update_yaxes(
        type="category",
        categoryorder="array",
        categoryarray=chart_data[
            "event_label"
        ].tolist(),
        autorange="reversed",
        automargin=True
    )

    return fig