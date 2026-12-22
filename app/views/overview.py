"""
Energy Intelligence
Executive Overview Page
"""

import streamlit as st

from app.export_components import render_csv_download
from app.performance_export_service import (
    create_building_performance_export,
)

from app.data_loader import calculate_portfolio_kpis

from app.performance_components import (
    render_performance_comparisons
)


def render():

    # ========================================================
    # FILTER CONTEXT
    # ========================================================

    filters = st.session_state.get("filter_context", {})

    building_ids = filters.get("building_ids")

    kpis = calculate_portfolio_kpis(building_ids)


    # ========================================================
    # KPI FORMATTING
    # ========================================================

    risk_coverage = (
        f"{kpis['risk_coverage_pct']:.2f}%"
        if kpis["risk_coverage_pct"] is not None
        else "N/A"
    )

    anomaly_rate = (
        f"{kpis['anomaly_rate_pct']:.2f}%"
        if kpis["anomaly_rate_pct"] is not None
        else "N/A"
    )


    # ========================================================
    # PAGE HEADER
    # ========================================================

    st.title("Executive Overview")

    st.caption(
        "Building Energy Monitoring & Inspection Prioritization"
    )

    st.divider()


    # ========================================================
    # PORTFOLIO PERFORMANCE
    # ========================================================

    st.subheader("Portfolio Performance")

    st.caption(
        "Selected building portfolio | "
        "Full historical test period: Oct–Dec 2017"
    )

    kpi_1, kpi_2, kpi_3, kpi_4 = st.columns(4)

    with kpi_1:

        st.metric(
            "Total Buildings",
            f"{kpis['total_buildings']:,}",
            border=True,
            help="Number of buildings in the selected portfolio."
        )

        st.caption("Building Portfolio")

    with kpi_2:

        st.metric(
            "Total Sites",
            f"{kpis['total_sites']:,}",
            border=True,
            help="Number of sites represented by selected buildings."
        )

        st.caption("Monitoring Locations")

    with kpi_3:

        st.metric(
            "Risk-Scored Buildings",
            f"{kpis['risk_scored_buildings']:,}",
            border=True,
            help="Buildings with a valid composite risk score."
        )

        st.caption(f"{risk_coverage} Assessment Coverage")

    with kpi_4:

        st.metric(
            "Anomaly Rate",
            anomaly_rate,
            border=True,
            help=(
                "High and Critical anomaly candidates divided "
                "by evaluated hourly records."
            )
        )

        st.caption(
            f"{kpis['total_anomaly_records']:,} Anomaly Candidates"
        )

    st.caption(
        "Portfolio KPIs respond to site, building type and "
        "building filters. Date-specific calculations are "
        "not yet enabled."
    )

    st.divider()


    # ========================================================
    # BUILDING PERFORMANCE COMPARISONS
    # ========================================================

    render_performance_comparisons(
        building_ids=building_ids
    )

    with st.expander("Export Portfolio Building Performance"):

        st.caption(
            "Historical energy performance for the selected "
            "portfolio. Sidebar building filters are applied. "
            "Independent of the operational date range."
        )

        performance_payload = create_building_performance_export(
            building_ids=building_ids,
            site_id=filters.get("site"),
            building_id=filters.get("building"),
        )

        render_csv_download(
            payload=performance_payload,
            label="Download Portfolio Building Performance CSV",
            key="download_overview_portfolio_performance",
        )


    st.divider()


    # ========================================================
    # ENERGY PERFORMANCE
    # ========================================================

    left_column, right_column = st.columns([2, 1])

    with left_column:

        with st.container(border=True):

            st.subheader("Energy Consumption")

            st.caption("Actual vs. Predicted Consumption")

            st.info(
                "Energy consumption visualization pending."
            )

    with right_column:

        with st.container(border=True):

            st.subheader("Risk Distribution")

            st.caption("Building Inspection Priority")

            st.info(
                "Risk distribution visualization pending."
            )


    # ========================================================
    # INSPECTION AND ANOMALY SUMMARY
    # ========================================================

    inspection_column, anomaly_column = st.columns(2)

    with inspection_column:

        with st.container(border=True):

            st.subheader("Top Inspection Priorities")

            st.info("Building risk ranking pending.")

    with anomaly_column:

        with st.container(border=True):

            st.subheader("Anomaly Summary")

            st.info("Anomaly detection results pending.")