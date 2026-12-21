import pandas as pd
import plotly.graph_objects as go


ACTUAL_COLOR = "#38D9A9"
PREDICTED_COLOR = "#60A5FA"

SEVERITY_COLORS = {
    "Normal": "#22C55E",
    "Warning": "#EAB308",
    "High": "#F97316",
    "Critical": "#EF4444"
}


# ========================================================
# ENERGY CONSUMPTION AND ANOMALY DETECTION CHART
# ========================================================

def create_anomaly_consumption_chart(data):
    """Visualize observed consumption, predictions and anomalies."""

    required_columns = {
        "timestamp",
        "building_id",
        "actual_kwh",
        "predicted_kwh",
        "residual_kwh",
        "severity",
        "deviation_direction",
        "threshold_ratio"
    }

    missing_columns = required_columns.difference(
        data.columns
    )

    if missing_columns:
        raise ValueError(
            f"Missing anomaly columns: {sorted(missing_columns)}"
        )

    if data.empty:
        raise ValueError("No anomaly records available.")

    chart_data = data.copy()

    if chart_data["building_id"].nunique() != 1:
        raise ValueError(
            "Please select a single building."
        )

    chart_data["timestamp"] = pd.to_datetime(
        chart_data["timestamp"]
    )

    chart_data = chart_data.sort_values("timestamp")

    if chart_data["timestamp"].isna().any():
        raise ValueError("Invalid timestamps detected.")

    if chart_data["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps detected.")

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

    # Observed electricity consumption
    fig.add_trace(
        go.Scatter(
            x=hourly_data["timestamp"],
            y=hourly_data["actual_kwh"],
            name="Actual Consumption",
            mode="lines",
            line=dict(
                color=ACTUAL_COLOR,
                width=2
            ),
            connectgaps=False,
            hovertemplate=(
                "%{y:,.3f} kWh"
                "<extra>Actual</extra>"
            )
        )
    )

    # Expected electricity consumption
    fig.add_trace(
        go.Scatter(
            x=hourly_data["timestamp"],
            y=hourly_data["predicted_kwh"],
            name="Predicted Consumption",
            mode="lines",
            line=dict(
                color=PREDICTED_COLOR,
                width=2,
                dash="dash"
            ),
            connectgaps=False,
            hovertemplate=(
                "%{y:,.3f} kWh"
                "<extra>Predicted</extra>"
            )
        )
    )

    # Severity-specific anomaly markers
    marker_sizes = {
        "Warning": 7,
        "High": 9,
        "Critical": 11
    }

    for severity in ["Warning", "High", "Critical"]:

        severity_data = chart_data[
            chart_data["severity"] == severity
        ]

        if severity_data.empty:
            continue

        custom_data = severity_data[
            [
                "predicted_kwh",
                "residual_kwh",
                "deviation_direction",
                "threshold_ratio"
            ]
        ].to_numpy()

        fig.add_trace(
            go.Scatter(
                x=severity_data["timestamp"],
                y=severity_data["actual_kwh"],
                name=severity,
                mode="markers",
                marker=dict(
                    color=SEVERITY_COLORS[severity],
                    size=marker_sizes[severity],
                    symbol=(
                        "diamond"
                        if severity == "Critical"
                        else "circle"
                    ),
                    line=dict(
                        color="#172233",
                        width=1
                    )
                ),
                customdata=custom_data,
                hovertemplate=(
                    "Actual: %{y:,.3f} kWh<br>"
                    "Predicted: %{customdata[0]:,.3f} kWh<br>"
                    "Residual: %{customdata[1]:,.3f} kWh<br>"
                    "Direction: %{customdata[2]}<br>"
                    "Threshold Ratio: %{customdata[3]:,.2f}"
                    "<extra>%{fullData.name}</extra>"
                )
            )
        )

    fig.update_layout(
        title="Energy Consumption & Anomaly Detection",
        template="plotly_dark",
        paper_bgcolor="#172233",
        plot_bgcolor="#172233",
        font=dict(color="#F1F5F9"),
        height=500,
        hovermode="closest",
        dragmode="zoom",
        xaxis_title="Date & Time (Local Time)",
        yaxis_title="Energy Consumption (kWh)",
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
        rangemode="tozero"
    )

    return fig