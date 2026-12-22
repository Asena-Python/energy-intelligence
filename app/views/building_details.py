"""Building-level energy performance and engineering analysis."""

import streamlit as st

from app.building_detail_service import (
    get_building_detail_inventory,
)

from app.building_detail_components import (
    render_building_detail_overview,
)

from app.building_energy_components import (
    render_building_energy_performance,
)

from app.building_operational_components import (
    render_building_operational_analysis,
)

from app.building_risk_analysis_components import (
    render_building_risk_analysis,
)

from app.building_forecast_service import (
    validate_forecast_period,
)


def render():
    """Render the integrated building details dashboard."""

    st.title("Building Details")

    st.caption(
        "Building-Level Energy Performance & "
        "Engineering Analysis"
    )

    st.divider()

    # ========================================================
    # SHARED FILTER CONTEXT
    # ========================================================

    context = st.session_state.get("filter_context")

    if context is None:

        st.error(
            "Dashboard filter context is unavailable."
        )

        return None

    required_context = {
        "site",
        "building_type",
        "building",
        "start_date",
        "end_date",
        "building_ids",
    }

    missing_context = required_context.difference(
        context.keys()
    )

    if missing_context:

        raise ValueError(
            f"Missing filter context: {sorted(missing_context)}"
        )

    building_ids = context["building_ids"]

    start_date = context["start_date"]

    end_date = context["end_date"]

    validate_forecast_period(
        start_date,
        end_date,
    )

    if not building_ids:

        st.info(
            "No buildings match the selected filters."
        )

        return None

    # ========================================================
    # FILTERED BUILDING INVENTORY
    # ========================================================

    with st.spinner(
        "Loading building assessment data..."
    ):

        inventory = get_building_detail_inventory(
            building_ids
        )

    if inventory.empty:

        st.info(
            "No building assessment data is available "
            "for the selected filters."
        )

        return None

    if set(inventory["building_id"]) != set(building_ids):

        raise ValueError(
            "Building inventory and filter context mismatch."
        )

    # ========================================================
    # BUILDING SELECTION, PROFILE AND KPI OVERVIEW
    # ========================================================

    detail = render_building_detail_overview(
        inventory
    )

    if detail is None:

        return None

    building_id = detail["building_id"]

    site_id = detail["profile"]["site_id"]

    if building_id not in building_ids:

        raise ValueError(
            "Selected building is outside the filter scope."
        )

    if (
        context["site"] != "All Sites"
        and site_id != context["site"]
    ):

        raise ValueError(
            "Selected building site mismatch."
        )

    if (
        context["building"] != "All Buildings"
        and building_id != context["building"]
    ):

        raise ValueError(
            "Selected building filter mismatch."
        )

    # ========================================================
    # BUILDING ANALYSIS SECTIONS
    # ========================================================

    st.divider()

    energy_tab, operational_tab, risk_tab = st.tabs([
        "Energy Performance",
        "Operational Analysis",
        "Risk & Engineering Assessment",
    ])

    # ========================================================
    # HISTORICAL ENERGY PERFORMANCE
    # ========================================================

    with energy_tab:

        energy_result = (
            render_building_energy_performance(
                detail
            )
        )

    # ========================================================
    # SELECTED PERIOD OPERATIONAL ANALYSIS
    # ========================================================

    with operational_tab:

        operational_result = (
            render_building_operational_analysis(
                detail,
                start_date,
                end_date,
            )
        )

    # ========================================================
    # HISTORICAL RISK AND RECOMMENDATIONS
    # ========================================================

    with risk_tab:

        risk_result = render_building_risk_analysis(
            inventory,
            detail,
        )

    # ========================================================
    # CROSS-COMPONENT CONTEXT VALIDATION
    # ========================================================

    components = {
        "energy": energy_result,
        "operational": operational_result,
        "risk": risk_result,
    }

    for component, result in components.items():

        if result["building_id"] != building_id:

            raise ValueError(
                f"{component} building context mismatch."
            )

    if operational_result["site_id"] != site_id:

        raise ValueError(
            "Operational analysis site mismatch."
        )

    if risk_result["site_id"] != site_id:

        raise ValueError(
            "Risk analysis site mismatch."
        )

    if (
        operational_result["start_date"]
        != start_date.isoformat()
        or operational_result["end_date"]
        != end_date.isoformat()
    ):

        raise ValueError(
            "Operational analysis date mismatch."
        )

    if (
        risk_result["inspection_priority"]
        != detail["assessment"]["inspection_priority"]
    ):

        raise ValueError(
            "Inspection priority mismatch."
        )

    # ========================================================
    # ANALYSIS SCOPE AND ENGINEERING DISCLAIMER
    # ========================================================

    st.divider()

    st.caption(
        "Historical energy performance and inspection "
        "risk assessments remain independent of the "
        "selected operational date range."
    )

    st.caption(
        "Forecasting and anomaly analysis use the "
        "selected historical test period."
    )

    st.caption(
        "This dashboard supports engineering inspection "
        "prioritization. Identified anomalies and risk "
        "indicators require technical verification."
    )

    # ========================================================
    # INTEGRATED PAGE RESULT
    # ========================================================

    return {
        "building_id": building_id,
        "site_id": site_id,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "filtered_building_count": len(inventory),
        "detail": detail,
        "energy": energy_result,
        "operational": operational_result,
        "risk": risk_result,
    }
