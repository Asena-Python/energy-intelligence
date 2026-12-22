"""Building-level historical forecast visualization."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.building_detail_components import (
    format_building_value,
)

from app.building_forecast_service import (
    get_building_forecast,
)

from app.chart_config import (
    PLOTLY_CONFIG,
    apply_chart_style,
    ACTUAL_COLOR,
    PREDICTED_COLOR,
)


# ============================================================
# FORECAST CHART DATA PREPARATION
# ============================================================

def prepare_forecast_chart_data(data):
    """Preserve missing hourly observations as chart gaps."""

    if data.empty:
        return data.copy()

    result = data.copy()

    result["timestamp"] = pd.to_datetime(
        result["timestamp"]
    )

    result = result.sort_values("timestamp")

    hourly_index = pd.date_range(
        start=result["timestamp"].min(),
        end=result["timestamp"].max(),
        freq="h",
    )

    result = (
        result.set_index("timestamp")
        .reindex(hourly_index)
        .rename_axis("timestamp")
        .reset_index()
    )

    return result


# ============================================================
# ACTUAL VS PREDICTED CONSUMPTION
# ============================================================

def create_building_forecast_chart(data):
    """Visualize observed and predicted hourly consumption."""

    if data.empty:
        return None

    chart_data = prepare_forecast_chart_data(data)

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=chart_data["timestamp"],
            y=chart_data["actual_kwh"],
            name="Actual Consumption",
            mode="lines",
            line=dict(
                color=ACTUAL_COLOR,
                width=2,
            ),
            connectgaps=False,
            hovertemplate=(
                "%{x}<br>"
                "Actual: %{y:,.2f} kWh"
                "<extra></extra>"
            ),
        )
    )

    figure.add_trace(
        go.Scatter(
            x=chart_data["timestamp"],
            y=chart_data["predicted_kwh"],
            name="Predicted Consumption",
            mode="lines",
            line=dict(
                color=PREDICTED_COLOR,
                width=2,
                dash="dash",
            ),
            connectgaps=False,
            hovertemplate=(
                "%{x}<br>"
                "Predicted: %{y:,.2f} kWh"
                "<extra></extra>"
            ),
        )
    )

    apply_chart_style(figure)

    figure.update_layout(
        title="Actual vs. Predicted Electricity Consumption",
        height=420,
        hovermode="x unified",
        xaxis_title="Local Timestamp",
        yaxis_title="Electricity Consumption (kWh)",
        showlegend=True,
    )

    figure.update_yaxes(rangemode="tozero")

    return figure


# ============================================================
# FORECAST RESIDUAL CHART
# ============================================================

def create_building_residual_chart(data):
    """Visualize signed historical forecast residuals."""

    if data.empty:
        return None

    chart_data = prepare_forecast_chart_data(data)

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=chart_data["timestamp"],
            y=chart_data["residual_kwh"],
            name="Forecast Residual",
            mode="lines",
            line=dict(
                color="#A78BFA",
                width=1.8,
            ),
            connectgaps=False,
            hovertemplate=(
                "%{x}<br>"
                "Residual: %{y:,.2f} kWh"
                "<extra></extra>"
            ),
        )
    )

    apply_chart_style(figure)

    figure.add_hline(
        y=0,
        line_dash="dash",
        line_color="#94A3B8",
    )

    figure.update_layout(
        title="Forecast Residuals",
        height=340,
        xaxis_title="Local Timestamp",
        yaxis_title="Actual - Predicted (kWh)",
        showlegend=False,
    )

    return figure


# ============================================================
# FORECAST KPI COMPONENT
# ============================================================

def render_building_forecast_kpis(summary):
    """Display selected-period forecast performance."""

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Actual Energy",
            format_building_value(
                summary["actual_energy_kwh"],
                suffix=" kWh",
            ),
            border=True,
        )

        st.metric(
            "MAE",
            format_building_value(
                summary["mae_kwh"],
                decimals=4,
                suffix=" kWh",
            ),
            border=True,
        )

    with col2:

        st.metric(
            "Predicted Energy",
            format_building_value(
                summary["predicted_energy_kwh"],
                suffix=" kWh",
            ),
            border=True,
        )

        st.metric(
            "RMSE",
            format_building_value(
                summary["rmse_kwh"],
                decimals=4,
                suffix=" kWh",
            ),
            border=True,
        )

    with col3:

        st.metric(
            "Mean Bias",
            format_building_value(
                summary["mean_bias_kwh"],
                decimals=4,
                suffix=" kWh",
            ),
            border=True,
            help=(
                "Actual minus predicted consumption. "
                "Positive values indicate underprediction."
            ),
        )

        st.metric(
            "Forecast Coverage",
            format_building_value(
                summary["forecast_coverage_pct"],
                suffix="%",
            ),
            border=True,
        )

    st.progress(
        summary["forecast_coverage_pct"] / 100,
        text=(
            f'{summary["available_hours"]:,} / '
            f'{summary["expected_hours"]:,} '
            "hourly forecast records available"
        ),
    )

    if summary["missing_hours"] > 0:

        st.info(
            f'{summary["missing_hours"]:,} expected hourly '
            "records are unavailable. Energy totals represent "
            "available observations only."
        )

    st.caption(
        "MAE and RMSE describe hourly prediction errors "
        "within the selected building and date range."
    )


# ============================================================
# INTEGRATED FORECAST COMPONENT
# ============================================================

def render_building_forecast(
    detail,
    start_date,
    end_date,
):
    """Render historical building forecast analytics."""

    st.header("Building Energy Forecast")

    st.caption(
        f'{detail["building_id"]} | '
        f'{start_date:%d %b %Y} - '
        f'{end_date:%d %b %Y}'
    )

    st.caption(
        "Historical one-hour-ahead forecasting evaluation"
    )

    with st.spinner("Loading building forecast..."):

        result = get_building_forecast(
            detail,
            start_date,
            end_date,
        )

    data = result["predictions"]
    summary = result["summary"]

    render_building_forecast_kpis(summary)

    if not summary["forecast_available"]:

        st.info(
            "No valid forecast observations are available "
            "for the selected building and date range."
        )

        return result

    forecast_tab, residual_tab, records_tab = st.tabs([
        "Consumption Forecast",
        "Forecast Residuals",
        "Hourly Records",
    ])

    with forecast_tab:

        st.plotly_chart(
            create_building_forecast_chart(data),
            width="stretch",
            config=PLOTLY_CONFIG,
            key="building_detail_forecast_chart",
        )

        st.caption(
            "Actual and predicted consumption are compared "
            "over matching hourly observations."
        )

    with residual_tab:

        st.plotly_chart(
            create_building_residual_chart(data),
            width="stretch",
            config=PLOTLY_CONFIG,
            key="building_detail_residual_chart",
        )

        st.caption(
            "Positive residuals indicate underprediction. "
            "Negative residuals indicate overprediction."
        )

        st.caption(
            "Forecast residuals alone do not confirm "
            "anomalies or equipment faults."
        )

    with records_tab:

        display_data = data[
            [
                "timestamp",
                "actual_kwh",
                "predicted_kwh",
                "residual_kwh",
                "absolute_residual_kwh",
            ]
        ].copy()

        st.dataframe(
            display_data,
            hide_index=True,
            width="stretch",
            column_config={
                "timestamp": st.column_config.DatetimeColumn(
                    "Local Timestamp",
                    format="YYYY-MM-DD HH:mm",
                ),
                "actual_kwh": st.column_config.NumberColumn(
                    "Actual (kWh)",
                    format="%.4f",
                ),
                "predicted_kwh": st.column_config.NumberColumn(
                    "Predicted (kWh)",
                    format="%.4f",
                ),
                "residual_kwh": st.column_config.NumberColumn(
                    "Residual (kWh)",
                    format="%.4f",
                ),
                "absolute_residual_kwh":
                    st.column_config.NumberColumn(
                        "Absolute Error (kWh)",
                        format="%.4f",
                    ),
            },
        )

    st.caption(
        "This analysis evaluates historical predictions. "
        "It is not a live forecast of future electricity demand."
    )

    return result
