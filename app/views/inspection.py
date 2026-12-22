"""Building inspection priority dashboard."""

import streamlit as st

from app.export_components import render_csv_download
from app.risk_export_service import (
    create_risk_ranking_export,
    create_inspection_action_plan_export,
    create_data_quality_action_plan_export,
)

from app.inspection_components import (
    render_inspection_ranking,
)

from app.risk_analytics_components import (
    render_risk_analytics,
)

from app.risk_driver_components import (
    render_portfolio_risk_drivers,
    render_building_risk_drivers,
)

from app.priority_components import (
    render_priority_distribution,
    render_priority_assessment_summary,
    render_priority_methodology,
)

from app.priority_filter_components import (
    render_priority_filter,
)

from app.recommendation_components import (
    render_portfolio_recommendations,
    render_building_recommendations,
    render_recommendation_action_plans,
)

from app.risk_service import (
    get_filtered_risk_inventory,
    calculate_risk_kpis,
    get_selected_inspection_ranking,
)


def render():

    st.title("Inspection Priority")

    st.caption(
        "Engineering Risk Assessment & "
        "Building Inspection Prioritization"
    )

    filters = st.session_state.get(
        "filter_context", {}
    )

    building_ids = filters.get(
        "building_ids", []
    )

    if not building_ids:

        st.warning(
            "No buildings match the selected filters."
        )

        return

    st.caption(
        "Historical risk assessment | "
        "Operational evaluation period: Oct–Dec 2017"
    )

    st.info(
        "Risk scores represent the complete historical assessment. "
        "Site, building type and building filters are applied. "
        "The analysis date filter does not recalculate risk scores."
    )

    # ========================================================
    # RISK DATA INTEGRATION
    # ========================================================

    try:

        with st.spinner(
            "Loading building risk assessment..."
        ):

            inventory = get_filtered_risk_inventory(
                building_ids
            )

            kpis = calculate_risk_kpis(inventory)

            portfolio_ranking = (
                get_selected_inspection_ranking(
                    inventory
                )
            )

    except Exception as error:

        st.error(
            f"Risk assessment could not be loaded: {error}"
        )

        return

    if inventory.empty:

        st.warning(
            "No risk assessment records available."
        )

        return

    st.success(
        "Building risk assessment loaded successfully."
    )

    # ========================================================
    # RISK ASSESSMENT KPIs
    # ========================================================

    st.subheader("Risk Assessment Summary")

    coverage = kpis["assessment_coverage_pct"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Selected Buildings",
        f"{kpis['total_buildings']:,}",
        border=True,
    )

    col2.metric(
        "Risk Scored Buildings",
        f"{kpis['scored_buildings']:,}",
        border=True,
    )

    col3.metric(
        "Assessment Coverage",
        f"{coverage:.2f}%"
        if coverage is not None
        else "N/A",
        border=True,
    )

    st.divider()

    # ========================================================
    # INSPECTION PRIORITY DISTRIBUTION
    # ========================================================

    render_priority_distribution(inventory)

    st.divider()

    # ========================================================
    # INSPECTION & ASSESSMENT SUMMARY
    # ========================================================

    render_priority_assessment_summary(inventory)

    # ========================================================
    # CLASSIFICATION METHODOLOGY
    # ========================================================

    render_priority_methodology()

    st.divider()

    # ========================================================
    # PORTFOLIO RISK SCORE ANALYTICS
    # ========================================================

    render_risk_analytics(inventory)

    st.divider()

    # ========================================================
    # PORTFOLIO ENERGY RISK DRIVERS
    # ========================================================

    render_portfolio_risk_drivers(inventory)

    st.divider()

    # ========================================================
    # PORTFOLIO ENGINEERING RECOMMENDATIONS
    # ========================================================

    render_portfolio_recommendations(inventory)

    st.divider()

    # ========================================================
    # LOCAL INSPECTION PRIORITY FILTER
    # ========================================================

    filtered_inventory = render_priority_filter(
        inventory
    )

    st.divider()

    # ========================================================
    # FILTERED BUILDING RISK RANKING
    # ========================================================

    filtered_ids = filtered_inventory[
        "building_id"
    ]

    ranking = portfolio_ranking.loc[
        portfolio_ranking["building_id"].isin(
            filtered_ids
        )
    ].copy()

    st.caption(
        "Building lists reflect the local inspection "
        "priority filter. Selected and global risk ranks "
        "retain their original portfolio positions."
    )

    render_inspection_ranking(ranking)

    st.divider()

    # ========================================================
    # BUILDING-LEVEL ENERGY RISK DRIVERS
    # ========================================================

    st.caption(
        "Building-level risk driver analysis reflects "
        "the local inspection priority filter."
    )

    render_building_risk_drivers(filtered_inventory)

    st.divider()

    # ========================================================
    # BUILDING ENGINEERING RECOMMENDATIONS
    # ========================================================

    st.caption(
        "Building engineering recommendations reflect "
        "the local inspection priority filter."
    )

    render_building_recommendations(filtered_inventory)

    st.divider()

    # ========================================================
    # ENGINEERING INSPECTION ACTION PLANS
    # ========================================================

    st.caption(
        "Action plans reflect the local inspection "
        "priority filter."
    )

    render_recommendation_action_plans(filtered_inventory)

    st.divider()

    with st.expander("Export Inspection & Engineering Action Plans"):

        st.caption(
            "Historical risk assessment exports. "
            "Sidebar filters and selected inspection "
            "priority filters are applied."
        )

        ranking_payload = create_risk_ranking_export(
            filtered_inventory
        )

        inspection_payload = create_inspection_action_plan_export(
            filtered_inventory
        )

        quality_payload = create_data_quality_action_plan_export(
            filtered_inventory
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            render_csv_download(
                payload=ranking_payload,
                label="Download Inspection Ranking CSV",
                key="download_inspection_ranking",
            )

        with col2:

            render_csv_download(
                payload=inspection_payload,
                label="Download Inspection Action Plan CSV",
                key="download_inspection_action_plan",
            )

        with col3:

            render_csv_download(
                payload=quality_payload,
                label="Download Data Quality Action Plan CSV",
                key="download_inspection_data_quality_plan",
            )

        st.caption(
            "Inspection priorities are relative engineering "
            "assessment results and require on-site verification."
        )


    st.divider()

    # ========================================================
    # ENGINEERING DISCLAIMER
    # ========================================================

    st.warning(
        "Risk scores represent relative engineering inspection "
        "priorities, not confirmed equipment failures or "
        "calibrated failure probabilities."
    )
