import streamlit as st

from app.model_loader import get_forecasting_model_info
from app.prediction_service import generate_predictions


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
        with st.spinner("Generating electricity consumption forecasts..."):

            results = generate_predictions(
                site_id=site_id,
                building_id=building_id,
                start_date=start_date,
                end_date=end_date
            )

    except Exception as error:
        st.error(f"Forecast generation failed: {error}")
        return

    st.success("Electricity consumption forecasts generated successfully.")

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

    # ========================================================
    # FORECAST RESULTS
    # ========================================================

    st.subheader("Hourly Forecast Results")

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )