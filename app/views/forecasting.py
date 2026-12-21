import streamlit as st

from app.model_loader import get_forecasting_model_info
from app.prediction_service import generate_predictions
from app.energy_service import calculate_hourly_load_profile
from app.demand_components import render_demand_kpis

from app.charts import (
    create_actual_vs_predicted_chart,
    create_energy_forecast_chart,
    create_hourly_load_profile_chart
)


def render():

    st.title("Energy Forecasting")

    st.caption(
        "Machine Learning-Based Electricity Consumption Forecasting"
    )

    # ========================================================
    # MODEL INFORMATION
    # ========================================================

    try:
        model_info = get_forecasting_model_info()

    except Exception as error:
        st.error(f"Forecasting model could not be loaded: {error}")
        return

    st.success("Forecasting model loaded successfully.")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Model", "LightGBM", border=True)
    col1.caption(model_info["model_name"])

    col2.metric(
        "Model Version",
        model_info["model_version"],
        border=True
    )

    col3.metric(
        "Forecast Horizon",
        f"{model_info['forecast_horizon_hours']} Hour",
        border=True
    )

    col4.metric(
        "Input Features",
        model_info["input_features"],
        border=True
    )

    st.caption("Prediction target: Electricity consumption (kWh)")

    st.divider()

    # ========================================================
    # USER SELECTION
    # ========================================================

    st.subheader("Electricity Consumption Forecast")

    filters = st.session_state.get("filter_context", {})

    site_id = filters.get("site")
    building_id = filters.get("building")
    start_date = filters.get("start_date")
    end_date = filters.get("end_date")

    if not site_id or site_id == "All Sites":
        st.info("Please select a specific site from the sidebar.")
        return

    if not building_id or building_id == "All Buildings":
        st.info("Please select a specific building from the sidebar.")
        return

    st.write(f"**Selected Site:** {site_id}")
    st.write(f"**Selected Building:** {building_id}")
    st.write(f"**Selected Period:** {start_date} — {end_date}")

    st.caption(
        "Historical demonstration using one-hour-ahead forecasts "
        "and observed historical features."
    )

    # ========================================================
    # MODEL PREDICTION
    # ========================================================

    try:
        with st.spinner(
            "Generating electricity consumption forecasts..."
        ):

            results = generate_predictions(
                site_id=site_id,
                building_id=building_id,
                start_date=start_date,
                end_date=end_date
            )

    except Exception as error:
        st.error(f"Forecast generation failed: {error}")
        return

    if results.empty:
        st.warning(
            "No valid forecast records are available "
            "for the selected building and period."
        )
        return

    st.success(
        "Electricity consumption forecasts generated successfully."
    )

    # ========================================================
    # FORECAST PERFORMANCE KPIs
    # ========================================================

    actual_total = results["actual_kwh"].sum()
    predicted_total = results["predicted_kwh"].sum()
    mae = results["absolute_residual_kwh"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Actual Consumption",
        f"{actual_total:,.2f} kWh",
        border=True
    )

    col2.metric(
        "Predicted Consumption",
        f"{predicted_total:,.2f} kWh",
        border=True
    )

    col3.metric(
        "Mean Absolute Error",
        f"{mae:,.2f} kWh",
        border=True
    )

    col4.metric(
        "Prediction Records",
        f"{len(results):,}",
        border=True
    )

    st.caption(
        "Metrics are calculated using valid observed consumption records."
    )

    st.divider()

    # ========================================================
    # ACTUAL VS PREDICTED CONSUMPTION CHART
    # ========================================================

    st.subheader("Energy Consumption Comparison")

    st.caption(
        "Compare observed electricity consumption with "
        "one-hour-ahead LightGBM predictions."
    )

    try:

        comparison_chart = create_actual_vs_predicted_chart(
            results
        )

        st.plotly_chart(
            comparison_chart,
            width="stretch",
            key="actual_vs_predicted_chart",
            theme=None,
            config={
                "displaylogo": False,
                "scrollZoom": True,
                "responsive": True
            }
        )

        st.caption(
            "Use the range slider to explore specific periods. "
            "Hover over the chart to inspect hourly values. "
            "Missing hourly records are not replaced with zero consumption."
        )

    except Exception as error:

        st.warning(
            f"Consumption comparison chart could not be displayed: {error}"
        )

    st.divider()

    # ========================================================
    # ENERGY CONSUMPTION FORECAST PROFILE
    # ========================================================

    st.subheader("Energy Consumption Forecast Profile")

    st.caption(
        "Explore hourly forecast patterns, average predicted "
        "consumption and maximum predicted consumption."
    )

    average_forecast = results["predicted_kwh"].mean()
    maximum_forecast = results["predicted_kwh"].max()

    peak_index = results["predicted_kwh"].idxmax()

    peak_timestamp = results.loc[
        peak_index, "timestamp"
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average Hourly Forecast",
        f"{average_forecast:,.3f} kWh",
        border=True
    )

    col2.metric(
        "Maximum Hourly Forecast",
        f"{maximum_forecast:,.3f} kWh",
        border=True
    )

    col3.metric(
        "Forecast Peak Time",
        peak_timestamp.strftime("%d %b %H:%M"),
        border=True
    )

    try:

        forecast_chart = create_energy_forecast_chart(
            results
        )

        st.plotly_chart(
            forecast_chart,
            width="stretch",
            key="energy_forecast_profile_chart",
            theme=None,
            config={
                "displaylogo": False,
                "scrollZoom": True,
                "responsive": True
            }
        )

        st.caption(
            "The yellow dotted line represents the average forecast "
            "for the selected period. The orange diamond identifies "
            "the maximum hourly forecast."
        )

    except Exception as error:

        st.warning(
            f"Forecast profile chart could not be displayed: {error}"
        )

    st.info(
        "Forecasts represent historical one-hour-ahead predictions. "
        "They are not live or multi-day future consumption forecasts."
    )

    st.divider()

    # ========================================================
    # HOURLY BUILDING LOAD PROFILE
    # ========================================================

    st.subheader("Hourly Building Load Profile")

    st.caption(
        "Compare observed weekday and weekend electricity "
        "consumption patterns across 24 hours."
    )

    try:

        load_profile = calculate_hourly_load_profile(
            results
        )

        weekday_profile = load_profile[
            load_profile["day_type"] == "Weekday"
        ]

        weekend_profile = load_profile[
            load_profile["day_type"] == "Weekend"
        ]

        weekday_count = int(
            weekday_profile["observation_count"].sum()
        )

        weekend_count = int(
            weekend_profile["observation_count"].sum()
        )

        weekday_average = (
            (
                weekday_profile["average_consumption_kwh"]
                * weekday_profile["observation_count"]
            ).sum() / weekday_count
            if weekday_count > 0
            else None
        )

        weekend_average = (
            (
                weekend_profile["average_consumption_kwh"]
                * weekend_profile["observation_count"]
            ).sum() / weekend_count
            if weekend_count > 0
            else None
        )

        weekend_ratio = (
            weekend_average / weekday_average * 100
            if (
                weekday_average is not None
                and weekend_average is not None
                and weekday_average > 0
            )
            else None
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Weekday Hourly Average",
            (
                f"{weekday_average:,.3f} kWh"
                if weekday_average is not None
                else "N/A"
            ),
            border=True
        )

        col1.caption(
            f"{weekday_count:,} valid observations"
        )

        col2.metric(
            "Weekend Hourly Average",
            (
                f"{weekend_average:,.3f} kWh"
                if weekend_average is not None
                else "N/A"
            ),
            border=True
        )

        col2.caption(
            f"{weekend_count:,} valid observations"
        )

        col3.metric(
            "Weekend / Weekday Ratio",
            (
                f"{weekend_ratio:,.2f}%"
                if weekend_ratio is not None
                else "N/A"
            ),
            border=True
        )

        col3.caption(
            "Based on average hourly consumption"
        )

        profile_chart = create_hourly_load_profile_chart(
            load_profile
        )

        st.plotly_chart(
            profile_chart,
            width="stretch",
            key="hourly_building_load_profile_chart",
            theme=None,
            config={
                "displaylogo": False,
                "scrollZoom": True,
                "responsive": True
            }
        )

        if weekday_count == 0 or weekend_count == 0:

            st.info(
                "The selected period does not contain valid "
                "observations for both day types."
            )

        st.caption(
            "Weekdays represent Monday to Friday. "
            "Weekends represent Saturday and Sunday. "
            "Hours are displayed in local time."
        )

        st.caption(
            "Profiles use valid observed records included in the "
            "forecast results. Missing consumption values are excluded "
            "while observed zero values are preserved."
        )

        with st.expander("View Hourly Load Profile Data"):

            st.dataframe(
                load_profile,
                width="stretch",
                hide_index=True
            )

    except Exception as error:

        st.warning(
            f"Hourly load profile could not be displayed: {error}"
        )

    st.divider()

    # ========================================================
    # FORECAST RESULTS
    # ========================================================

    render_demand_kpis(results)

    st.divider()

    st.subheader("Hourly Forecast Results")

    st.dataframe(
        results,
        width="stretch",
        hide_index=True
    )