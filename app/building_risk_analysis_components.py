"""Integrated building risk and engineering recommendation analysis."""

import streamlit as st

from app.export_components import render_csv_download
from app.risk_export_service import (
    create_risk_driver_export,
    create_building_recommendation_export,
)

from app.building_risk_components import (
    render_building_risk_assessment,
)

from app.building_risk_driver_components import (
    render_building_risk_driver_analysis,
)

from app.building_recommendation_components import (
    render_building_engineering_recommendations,
)


def render_building_risk_analysis(inventory, detail):
    """Render integrated historical building risk analysis."""

    building_id = detail["building_id"]

    site_id = detail["profile"]["site_id"]

    assessment = detail["assessment"]

    selected = inventory.loc[
        inventory["building_id"].eq(building_id)
    ]

    if len(selected) != 1:

        raise ValueError(
            "Expected exactly one selected building."
        )

    if selected.iloc[0]["site_id"] != site_id:

        raise ValueError(
            "Building risk analysis site mismatch."
        )

    st.header("Risk & Engineering Assessment")

    st.caption(
        f"{building_id} | {site_id} | "
        "Historical inspection prioritization"
    )

    assessment_tab, drivers_tab, recommendations_tab = (
        st.tabs([
            "Risk Assessment",
            "Risk Drivers",
            "Engineering Recommendations",
        ])
    )

    # ========================================================
    # RISK ASSESSMENT
    # ========================================================

    with assessment_tab:

        risk_result = render_building_risk_assessment(
            detail
        )

    # ========================================================
    # RISK DRIVER ANALYSIS
    # ========================================================

    with drivers_tab:

        driver_result = (
            render_building_risk_driver_analysis(
                inventory,
                detail,
            )
        )

    # ========================================================
    # ENGINEERING RECOMMENDATIONS
    # ========================================================

    with recommendations_tab:

        recommendation_result = (
            render_building_engineering_recommendations(
                inventory,
                detail,
            )
        )

    # ========================================================
    # INTEGRATED CONTEXT VALIDATION
    # ========================================================

    results = {
        "risk": risk_result,
        "drivers": driver_result,
        "recommendations": recommendation_result,
    }

    for component, result in results.items():

        if result["building_id"] != building_id:

            raise ValueError(
                f"{component} building context mismatch."
            )

        if (
            result["risk_score_available"]
            != assessment["risk_score_available"]
        ):

            raise ValueError(
                f"{component} risk availability mismatch."
            )

        if (
            result["assessment_scope"]
            != "Historical Risk Assessment"
        ):

            raise ValueError(
                f"{component} assessment scope mismatch."
            )

    if (
        risk_result["inspection_priority"]
        != recommendation_result["inspection_priority"]
    ):

        raise ValueError(
            "Risk and recommendation priority mismatch."
        )

    st.divider()

    st.caption(
        "Risk assessment, risk drivers and engineering "
        "recommendations use the same historical building "
        "assessment."
    )

    st.caption(
        "Changing the operational date range does not "
        "recalculate historical inspection risk scores."
    )

    st.caption(
        "Engineering verification is required before "
        "implementing corrective actions."
    )

    with st.expander("Export Risk & Engineering Assessment"):

        st.caption(
            "Historical risk assessment and engineering "
            "recommendations for the selected building."
        )

        driver_payload = create_risk_driver_export(
            inventory,
            building_id,
        )

        recommendation_payload = (
            create_building_recommendation_export(
                inventory,
                building_id,
            )
        )

        col1, col2 = st.columns(2)

        with col1:

            render_csv_download(
                payload=driver_payload,
                label="Download Risk Drivers CSV",
                key="download_detail_risk_drivers",
            )

        with col2:

            render_csv_download(
                payload=recommendation_payload,
                label="Download Engineering Recommendations CSV",
                key="download_detail_recommendations",
            )

        st.caption(
            "Historical assessment results are independent "
            "of the selected operational date range. "
            "Engineering recommendations require verification."
        )

    return {
        "building_id": building_id,
        "site_id": site_id,
        "risk_score_available": (
            assessment["risk_score_available"]
        ),
        "composite_risk_score": (
            assessment["composite_risk_score"]
        ),
        "inspection_priority": (
            assessment["inspection_priority"]
        ),
        "risk_assessment_status": (
            assessment["risk_assessment_status"]
        ),
        "risk": risk_result,
        "drivers": driver_result,
        "recommendations": recommendation_result,
        "assessment_scope": "Historical Risk Assessment",
    }
