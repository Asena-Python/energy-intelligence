import pandas as pd
import plotly.graph_objects as go


ACTUAL_COLOR = "#38D9A9"
PREDICTED_COLOR = "#60A5FA"
AVERAGE_COLOR = "#EAB308"
PEAK_COLOR = "#F97316"

WEEKDAY_COLOR = "#38D9A9"
WEEKEND_COLOR = "#60A5FA"


# ========================================================
# ACTUAL VS PREDICTED CONSUMPTION CHART
# ========================================================

def create_actual_vs_predicted_chart(data):
    """Create an interactive energy consumption comparison chart."""

    required_columns = {
        "timestamp",
        "actual_kwh",
        "predicted_kwh"
    }

    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing chart columns: {sorted(missing_columns)}"
        )

    if data.empty:
        raise ValueError("No consumption data available.")

    chart_data = data.copy()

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

    chart_data = (
        chart_data
        .set_index("timestamp")
        .reindex(full_hourly_index)
        .rename_axis("timestamp")
        .reset_index()
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=chart_data["timestamp"],
            y=chart_data["actual_kwh"],
            name="Actual Consumption",
            mode="lines",
            line=dict(
                color=ACTUAL_COLOR,
                width=2
            ),
            connectgaps=False,
            hovertemplate="%{y:,.2f} kWh<extra>Actual</extra>"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=chart_data["timestamp"],
            y=chart_data["predicted_kwh"],
            name="Predicted Consumption",
            mode="lines",
            line=dict(
                color=PREDICTED_COLOR,
                width=2,
                dash="dash"
            ),
            connectgaps=False,
            hovertemplate="%{y:,.2f} kWh<extra>Predicted</extra>"
        )
    )

    fig.update_layout(
        title="Actual vs. Predicted Energy Consumption",
        template="plotly_dark",
        paper_bgcolor="#172233",
        plot_bgcolor="#172233",
        font=dict(color="#F1F5F9"),
        height=450,
        hovermode="x unified",
        dragmode="zoom",
        xaxis_title="Date & Time",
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
        rangeslider_visible=True
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(148,163,184,0.12)",
        rangemode="tozero"
    )

    return fig


# ========================================================
# ENERGY CONSUMPTION FORECAST CHART
# ========================================================

def create_energy_forecast_chart(data):
    """Visualize historical one-hour-ahead energy forecasts."""

    required_columns = {
        "timestamp",
        "predicted_kwh"
    }

    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing forecast columns: {sorted(missing_columns)}"
        )

    if data.empty:
        raise ValueError("No forecast data available.")

    chart_data = data[
        ["timestamp", "predicted_kwh"]
    ].copy()

    chart_data["timestamp"] = pd.to_datetime(
        chart_data["timestamp"]
    )

    chart_data = chart_data.sort_values("timestamp")

    if chart_data["timestamp"].isna().any():
        raise ValueError("Invalid forecast timestamps.")

    if chart_data["timestamp"].duplicated().any():
        raise ValueError("Duplicate forecast timestamps.")

    valid_forecasts = chart_data.dropna(
        subset=["predicted_kwh"]
    )

    if valid_forecasts.empty:
        raise ValueError("No valid forecast values available.")

    average_forecast = valid_forecasts[
        "predicted_kwh"
    ].mean()

    peak_index = valid_forecasts[
        "predicted_kwh"
    ].idxmax()

    peak_timestamp = valid_forecasts.loc[
        peak_index, "timestamp"
    ]

    peak_forecast = valid_forecasts.loc[
        peak_index, "predicted_kwh"
    ]

    full_hourly_index = pd.date_range(
        start=chart_data["timestamp"].min(),
        end=chart_data["timestamp"].max(),
        freq="h"
    )

    chart_data = (
        chart_data
        .set_index("timestamp")
        .reindex(full_hourly_index)
        .rename_axis("timestamp")
        .reset_index()
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=chart_data["timestamp"],
            y=chart_data["predicted_kwh"],
            name="Hourly Forecast",
            mode="lines",
            line=dict(
                color=PREDICTED_COLOR,
                width=2
            ),
            connectgaps=False,
            hovertemplate=(
                "%{y:,.3f} kWh"
                "<extra>Forecast</extra>"
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[
                chart_data["timestamp"].min(),
                chart_data["timestamp"].max()
            ],
            y=[
                average_forecast,
                average_forecast
            ],
            name="Average Forecast",
            mode="lines",
            line=dict(
                color=AVERAGE_COLOR,
                width=2,
                dash="dot"
            ),
            hovertemplate=(
                "%{y:,.3f} kWh"
                "<extra>Average</extra>"
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[peak_timestamp],
            y=[peak_forecast],
            name="Maximum Forecast",
            mode="markers",
            marker=dict(
                color=PEAK_COLOR,
                size=12,
                symbol="diamond"
            ),
            hovertemplate=(
                "%{y:,.3f} kWh"
                "<extra>Maximum</extra>"
            )
        )
    )

    fig.update_layout(
        title="One-Hour-Ahead Energy Forecast Profile",
        template="plotly_dark",
        paper_bgcolor="#172233",
        plot_bgcolor="#172233",
        font=dict(color="#F1F5F9"),
        height=450,
        hovermode="x unified",
        dragmode="zoom",
        xaxis_title="Date & Time",
        yaxis_title="Forecast Consumption (kWh)",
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
                chart_data["timestamp"].min(),
                chart_data["timestamp"].max()
            ]
        )
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(148,163,184,0.12)",
        rangemode="tozero"
    )

    return fig


# ========================================================
# HOURLY BUILDING LOAD PROFILE CHART
# ========================================================

def create_hourly_load_profile_chart(profile):
    """Compare weekday and weekend hourly consumption profiles."""

    required_columns = {
        "day_type",
        "hour",
        "average_consumption_kwh",
        "median_consumption_kwh",
        "maximum_consumption_kwh",
        "observation_count"
    }

    missing_columns = required_columns.difference(
        profile.columns
    )

    if missing_columns:
        raise ValueError(
            f"Missing load profile columns: {sorted(missing_columns)}"
        )

    if profile.empty:
        raise ValueError("No load profile data available.")

    if profile["observation_count"].sum() == 0:
        raise ValueError("No valid load profile observations.")

    fig = go.Figure()

    day_styles = {
        "Weekday": {
            "color": WEEKDAY_COLOR,
            "dash": "solid"
        },
        "Weekend": {
            "color": WEEKEND_COLOR,
            "dash": "dash"
        }
    }

    for day_type, style in day_styles.items():

        day_data = (
            profile[profile["day_type"] == day_type]
            .sort_values("hour")
        )

        if day_data["observation_count"].sum() == 0:
            continue

        custom_data = day_data[
            [
                "median_consumption_kwh",
                "maximum_consumption_kwh",
                "observation_count"
            ]
        ].to_numpy()

        fig.add_trace(
            go.Scatter(
                x=day_data["hour"],
                y=day_data["average_consumption_kwh"],
                name=day_type,
                mode="lines+markers",
                line=dict(
                    color=style["color"],
                    width=3,
                    dash=style["dash"]
                ),
                marker=dict(size=6),
                customdata=custom_data,
                connectgaps=False,
                hovertemplate=(
                    "Average: %{y:,.3f} kWh<br>"
                    "Median: %{customdata[0]:,.3f} kWh<br>"
                    "Maximum: %{customdata[1]:,.3f} kWh<br>"
                    "Observations: %{customdata[2]:.0f}"
                    "<extra>%{fullData.name}</extra>"
                )
            )
        )

    fig.update_layout(
        title="Hourly Building Load Profile",
        template="plotly_dark",
        paper_bgcolor="#172233",
        plot_bgcolor="#172233",
        font=dict(color="#F1F5F9"),
        height=450,
        hovermode="x unified",
        dragmode="zoom",
        xaxis_title="Hour of Day (Local Time)",
        yaxis_title="Average Hourly Consumption (kWh)",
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
        tickmode="array",
        tickvals=list(range(24)),
        ticktext=[
            f"{hour:02d}:00"
            for hour in range(24)
        ],
        tickangle=-45,
        range=[-0.5, 23.5],
        showgrid=True,
        gridcolor="rgba(148,163,184,0.12)"
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(148,163,184,0.12)",
        rangemode="tozero"
    )

    return fig