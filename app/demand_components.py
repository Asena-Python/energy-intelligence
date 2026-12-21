import streamlit as st

from app.demand_service import calculate_demand_kpis


# ========================================================
# BUILDING DEMAND AND LOAD PERFORMANCE COMPONENT
# ========================================================

def render_demand_kpis(data):
    """Render engineering demand and load performance KPIs."""

    st.subheader("Building Demand & Load Performance")

    st.caption(
        "Engineering assessment of observed hourly electricity demand "
        "for the selected building and period."
    )

    try:

        kpis = calculate_demand_kpis(data)

        # ========================================================
        # DEMAND KPIs
        # ========================================================

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Base Load",
            f"{kpis['base_load_kw']:,.4f} kW",
            border=True
        )

        col1.caption("5th Percentile (P5)")

        col2.metric(
            "Peak Demand",
            f"{kpis['peak_demand_kw']:,.4f} kW",
            border=True
        )

        col2.caption("Maximum hourly average demand")

        col3.metric(
            "Average Demand",
            f"{kpis['average_demand_kw']:,.4f} kW",
            border=True
        )

        col3.caption("Mean hourly demand")

        # ========================================================
        # LOAD PERFORMANCE KPIs
        # ========================================================

        col4, col5, col6 = st.columns(3)

        col4.metric(
            "Load Factor",
            (
                f"{kpis['load_factor_pct']:,.2f}%"
                if kpis["load_factor_pct"] is not None
                else "N/A"
            ),
            border=True
        )

        col4.caption("Average demand / Peak demand")

        col5.metric(
            "Base Load Ratio",
            (
                f"{kpis['base_load_ratio_pct']:,.2f}%"
                if kpis["base_load_ratio_pct"] is not None
                else "N/A"
            ),
            border=True
        )

        col5.caption("Base load / Average demand")

        col6.metric(
            "Peak Demand Time",
            (
                kpis["peak_demand_time"].strftime(
                    "%d %b %H:%M"
                )
                if kpis["peak_demand_kw"] > 0
                else "N/A"
            ),
            border=True
        )

        if kpis["peak_demand_kw"] > 0:

            col6.caption(
                f"Peak occurred in "
                f"{kpis['peak_occurrence_count']:,} hourly records"
            )

        else:

            col6.caption("No positive demand recorded")

        # ========================================================
        # DATA COVERAGE AND ENGINEERING NOTES
        # ========================================================

        st.caption(
            f"Valid hourly observations: "
            f"{kpis['valid_observations']:,} | "
            f"Excluded input records: "
            f"{kpis['excluded_observations']:,}"
        )

        if kpis["peak_demand_kw"] == 0:

            st.warning(
                "All valid consumption records are zero. "
                "Verify meter operation, building activity "
                "and data quality before interpreting results."
            )

        st.caption(
            "Demand values represent average power over "
            "one-hour measurement intervals, not instantaneous "
            "power measurements."
        )

        st.caption(
            "Base load is estimated using the 5th percentile "
            "of observed hourly demand. Missing consumption "
            "records are excluded from calculations."
        )

        st.caption(
            "KPIs use valid observed records included in the "
            "forecast results. They may not represent all "
            "hours in the selected period."
        )

        with st.expander("View Demand KPI Methodology"):

            st.markdown(
                """
                **Base Load:** 5th percentile of hourly demand.

                **Peak Demand:** Maximum hourly average demand.

                **Average Demand:** Mean hourly demand.

                **Load Factor:** Average demand / Peak demand × 100.

                **Base Load Ratio:** Base load / Average demand × 100.

                **Peak Demand Time:** First occurrence of the
                maximum positive hourly demand in local time.

                These indicators support engineering assessment
                and do not independently confirm energy waste
                or equipment failures.
                """
            )

    except Exception as error:

        st.warning(
            f"Demand KPIs could not be displayed: {error}"
        )