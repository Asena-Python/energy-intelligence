"""Building inspection priority dashboard."""

import streamlit as st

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
    # FILTERED DATA QUALITY REVIEW
    # ========================================================

    st.subheader(
        "Buildings Requiring Data Review"
    )

    st.caption(
        "Unscored buildings matching the local "
        "inspection priority filter."
    )

    unscored = filtered_inventory.loc[
        filtered_inventory[
            "composite_risk_score"
        ].isna()
    ].copy()

    if filtered_inventory.empty:

        st.info(
            "No buildings match the selected "
            "inspection priority categories."
        )

    elif unscored.empty:

        st.info(
            "No unscored buildings match the "
            "current inspection priority filter."
        )

    else:

        review_columns = [
            "building_id",
            "site_id",
            "primaryspaceusage",
            "inspection_priority",
            "risk_assessment_status",
            "assessment_limitation",
        ]

        st.caption(
            f"{len(unscored):,} "
            f"{'building requires' if len(unscored) == 1 else 'buildings require'} "
            "data review before a composite risk "
            "score can be assigned."
        )

        st.dataframe(
            unscored[review_columns],
            width="stretch",
            hide_index=True,
            height=min(
                450,
                36 + 35 * len(unscored)
            ),
            column_config={

                "building_id":
                    st.column_config.TextColumn(
                        "Building ID",
                        width="medium",
                    ),

                "site_id":
                    st.column_config.TextColumn(
                        "Site",
                    ),

                "primaryspaceusage":
                    st.column_config.TextColumn(
                        "Building Type",
                    ),

                "inspection_priority":
                    st.column_config.TextColumn(
                        "Inspection Priority",
                    ),

                "risk_assessment_status":
                    st.column_config.TextColumn(
                        "Assessment Status",
                    ),

                "assessment_limitation":
                    st.column_config.TextColumn(
                        "Assessment Limitation",
                        width="large",
                    ),
            },
        )

    # ========================================================
    # ENGINEERING DISCLAIMER
    # ========================================================

    st.warning(
        "Risk scores represent relative engineering inspection "
        "priorities, not confirmed equipment failures or "
        "calibrated failure probabilities."
    )
