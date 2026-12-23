"""Data quality dashboard visualization components."""

import streamlit as st

from app.data_quality_service import (
    calculate_data_quality_kpis,
)


def format_quality_percentage(value):
    """Format available percentages without replacing missing data."""

    if value is None:
        return "N/A"

    return f"{value:,.2f}%"


def render_data_quality_kpis(data):
    """Render historical data quality and reliability KPIs."""

    kpis = calculate_data_quality_kpis(data)

    st.subheader("Data Quality Overview")

    st.caption(
        "Historical Data Completeness & Assessment Reliability"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Buildings",
        f"{kpis['total_buildings']:,}",
    )

    col2.metric(
        "Total Sites",
        f"{kpis['total_sites']:,}",
    )

    col3.metric(
        "Mean Electricity Completeness",
        format_quality_percentage(
            kpis["mean_electricity_completeness_pct"]
        ),
        help=(
            "Arithmetic mean of available building-level "
            "electricity completeness percentages."
        ),
    )

    col4.metric(
        "Critical Data Quality",
        f"{kpis['critical_quality_buildings']:,}",
        help="Buildings classified as Critical in the EDA assessment.",
    )

    col5, col6, col7, col8 = st.columns(4)

    with col5:

        st.metric(
            "Model Evaluation Coverage",
            format_quality_percentage(
                kpis["evaluation_coverage_pct"]
            ),
        )

        st.caption(
            f"{kpis['evaluated_buildings']:,} / "
            f"{kpis['total_buildings']:,} buildings"
        )

    with col6:

        st.metric(
            "Risk Assessment Coverage",
            format_quality_percentage(
                kpis["risk_assessment_coverage_pct"]
            ),
        )

        st.caption(
            f"{kpis['risk_scored_buildings']:,} / "
            f"{kpis['total_buildings']:,} buildings"
        )

    col7.metric(
        "Data Review Required",
        f"{kpis['data_review_buildings']:,}",
    )

    col8.metric(
        "Confidence Review Required",
        f"{kpis['confidence_review_buildings']:,}",
    )

    st.caption(
        "Coverage metrics are building-based. "
        "Historical quality indicators are independent "
        "of the selected operational date range."
    )

    if kpis["total_buildings"] == 0:

        st.info(
            "No buildings available for the selected filters."
        )

    elif kpis["risk_unscored_buildings"] > 0:

        st.warning(
            f"{kpis['risk_unscored_buildings']:,} buildings "
            "do not have a composite risk score. "
            "Review data availability and assessment "
            "limitations before prioritizing inspections."
        )

    return kpis
