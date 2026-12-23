"""Data Quality Dashboard."""

import streamlit as st

from app.data_quality_service import (
    get_data_quality_inventory,
)

from app.data_quality_components import (
    render_data_quality_kpis,
)

from app.data_quality_completeness_components import (
    render_electricity_completeness,
)

from app.data_quality_coverage_components import (
    render_assessment_coverage,
)

from app.data_quality_indicator_components import (
    render_energy_indicator_review,
)

from app.data_quality_action_components import (
    render_data_quality_actions,
)


def render():
    """Render historical data quality and assessment reliability."""

    st.title("Data Quality")

    st.caption(
        "Data Completeness & Assessment Reliability"
    )

    st.divider()

    filters = st.session_state.get("filter_context")

    if filters is None or "building_ids" not in filters:

        st.error("Dashboard filter context is unavailable.")

        return

    building_ids = filters["building_ids"]

    if not building_ids:

        st.info(
            "No buildings available for the selected filters."
        )

        return

    with st.spinner("Loading historical data quality indicators..."):

        data = get_data_quality_inventory(
            building_ids=building_ids
        )

    if data.empty:

        st.info("No data quality records available.")

        return

    if set(data["building_id"]) != set(building_ids):

        raise ValueError("Data quality page scope mismatch.")

    kpis = render_data_quality_kpis(data)

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs([
        "Electricity Completeness",
        "Assessment Coverage",
        "Energy Indicator Review",
        "Data Quality Actions",
    ])

    with tab1:

        completeness = render_electricity_completeness(data)

    with tab2:

        coverage = render_assessment_coverage(data)

    with tab3:

        indicators = render_energy_indicator_review(data)

    with tab4:

        actions = render_data_quality_actions(
            data,
            indicators,
        )

    if completeness["distribution"]["building_count"].sum() != len(data):

        raise ValueError("Quality distribution population mismatch.")

    if coverage["status_distribution"]["building_count"].sum() != len(data):

        raise ValueError("Assessment status population mismatch.")

    if len(indicators["records"]) != len(data):

        raise ValueError("Energy indicator population mismatch.")

    if actions["action_count"] != kpis["risk_unscored_buildings"]:

        raise ValueError("Data quality action population mismatch.")

    if actions["quality_export_rows"] != len(data):

        raise ValueError("Quality export population mismatch.")

    if actions["indicator_export_rows"] != len(data):

        raise ValueError("Indicator export population mismatch.")

    if actions["action_export_rows"] != actions["action_count"]:

        raise ValueError("Action export population mismatch.")

    st.divider()

    st.caption(
        "Assessment Scope: Historical Data Quality. "
        "Operational date filters do not recalculate "
        "historical completeness or risk assessment indicators."
    )

    st.warning(
        "Data quality limitations and unusual energy indicators "
        "require engineering verification. Missing assessments "
        "must not be interpreted as evidence of low risk."
    )

    return {
        "building_count": len(data),
        "site_count": data["site_id"].nunique(),
        "kpis": kpis,
        "completeness": completeness,
        "coverage": coverage,
        "indicators": indicators,
        "actions": actions,
        "assessment_scope": "Historical Data Quality",
    }
