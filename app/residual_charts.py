import numpy as np
import pandas as pd
import plotly.graph_objects as go

from app.anomaly_charts import SEVERITY_COLORS


# ========================================================
# RESIDUAL AND ANOMALY THRESHOLD CHART
# ========================================================

def create_residual_threshold_chart(data):
    """Visualize signed residuals and calibrated anomaly thresholds."""

    required_columns = {
        "timestamp",
        "building_id",
        "residual_kwh",
        "severity",
        "deviation_direction",
        "threshold_ratio",
        "warning_threshold_kwh",
        "high_threshold_kwh",
        "critical_threshold_kwh"
    }

    missing_columns = required_columns.difference(
        data.columns
    )

    if missing_columns:
        raise ValueError(
            f"Missing residual columns: {sorted(missing_columns)}"
        )

    if data.empty:
        raise ValueError("No residual records available.")

    chart_data = data.copy()

    if chart_data["building_id"].nunique() != 1:
        raise ValueError("Please select a single building.")

    chart_data["timestamp"] = pd.to_datetime(
        chart_data["timestamp"]
    )

    chart_data = chart_data.sort_values("timestamp")

    if chart_data["timestamp"].isna().any():
        raise ValueError("Invalid timestamps detected.")

    if chart_data["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps detected.")

    threshold_columns = [
        "warning_threshold_kwh",
        "high_threshold_kwh",
        "critical_threshold_kwh"
    ]

    thresholds = chart_data[threshold_columns].to_numpy(
        dtype=float
    )

    if not np.isfinite(thresholds).all():
        raise ValueError("Invalid anomaly thresholds detected.")

    if (thresholds < 0).any():
        raise ValueError("Negative anomaly thresholds detected.")

    if (
        (thresholds[:, 0] > thresholds[:, 1]).any()
        or
        (thresholds[:, 1] > thresholds[:, 2]).any()
    ):
        raise ValueError("Anomaly threshold order is invalid.")

    # Preserve missing hourly records
    full_hourly_index = pd.date_range(
        start=chart_data["timestamp"].min(),
        end=chart_data["timestamp"].max(),
        freq="h"
    )

    hourly_data = (
        chart_data
        .set_index("timestamp")
        .reindex(full_hourly_index)
        .rename_axis("timestamp")
        .reset_index()
    )

    fig = go.Figure()

    # ========================================================
    # POSITIVE AND NEGATIVE ANOMALY THRESHOLDS
    # ========================================================

    threshold_styles = {
        "Warning": "warning_threshold_kwh",
        "High": "high_threshold_kwh",
        "Critical": "critical_threshold_kwh"
    }

    for severity, column in threshold_styles.items():

        for direction in [1, -1]:

            fig.add_trace(
                go.Scatter(
                    x=hourly_data["timestamp"],
                    y=hourly_data[column] * direction,
                    name=f"{severity} Threshold",
                    legendgroup=f"{severity}_threshold",
                    showlegend=(direction == 1),
                    mode="lines",
                    line=dict(
                        color=SEVERITY_COLORS[severity],
                        width=1.5,
                        dash="dash"
                    ),
                    connectgaps=False,
                    hovertemplate=(
                        "%{y:,.3f} kWh"
                        f"<extra>{severity} Threshold</extra>"
                    )
                )
            )

    # ========================================================
    # SIGNED RESIDUAL LINE
    # ========================================================

    fig.add_trace(
        go.Scatter(
            x=hourly_data["timestamp"],
            y=hourly_data["residual_kwh"],
            name="Residual",
            mode="lines",
            line=dict(
                color="#60A5FA",
                width=2
            ),
            connectgaps=False,
            hovertemplate=(
                "%{y:,.3f} kWh"
                "<extra>Residual</extra>"
            )
        )
    )

    # ========================================================
    # SEVERITY MARKERS
    # ========================================================

    for severity in ["Warning", "High", "Critical"]:

        severity_data = chart_data[
            chart_data["severity"] == severity
        ]

        if severity_data.empty:
            continue

        custom_data = severity_data[
            [
                "deviation_direction",
                "threshold_ratio"
            ]
        ].to_numpy()

        fig.add_trace(
            go.Scatter(
                x=severity_data["timestamp"],
                y=severity_data["residual_kwh"],
                name=severity,
                mode="markers",
                marker=dict(
                    color=SEVERITY_COLORS[severity],
                    size=10 if severity == "Critical" else 7,
                    symbol=(
                        "diamond"
                        if severity == "Critical"
                        else "circle"
                    )
                ),
                customdata=custom_data,
                hovertemplate=(
                    "Residual: %{y:,.3f} kWh<br>"
                    "Direction: %{customdata[0]}<br>"
                    "Threshold Ratio: %{customdata[1]:,.2f}"
                    "<extra>%{fullData.name}</extra>"
                )
            )
        )

    # Zero residual reference line
    fig.add_hline(
        y=0,
        line_color="#94A3B8",
        line_width=1,
        line_dash="dot"
    )

    fig.update_layout(
        title="Residual & Anomaly Thresholds",
        template="plotly_dark",
        paper_bgcolor="#172233",
        plot_bgcolor="#172233",
        font=dict(color="#F1F5F9"),
        height=500,
        hovermode="closest",
        dragmode="zoom",
        xaxis_title="Date & Time (Local Time)",
        yaxis_title="Consumption Residual (kWh)",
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
            t=110,
            b=50
        )
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(148,163,184,0.12)",
        rangeslider=dict(
            visible=True,
            range=[
                hourly_data["timestamp"].min(),
                hourly_data["timestamp"].max()
            ]
        )
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(148,163,184,0.12)",
        zeroline=True
    )

    return fig