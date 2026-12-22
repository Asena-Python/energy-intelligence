import streamlit as st

from app.inspection_components import render_inspection_ranking
from app.risk_analytics_components import render_risk_analytics

from app.risk_service import (
    get_filtered_risk_inventory,
    calculate_risk_kpis,
    get_selected_inspection_ranking
)


def render():

    st.title("Inspection Priority")

    st.caption(
        "Engineering Risk Assessment & Building Inspection Prioritization"
    )

    filters = st.session_state.get("filter_context", {})
    building_ids = filters.get("building_ids", [])

    if not building_ids:
        st.warning("No buildings match the selected filters.")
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
        with st.spinner("Loading building risk assessment..."):

            inventory = get_filtered_risk_inventory(
                building_ids
            )

            kpis = calculate_risk_kpis(inventory)

            ranking = get_selected_inspection_ranking(inventory)

    except Exception as error:
        st.error(f"Risk assessment could not be loaded: {error}")
        return

    if inventory.empty:
        st.warning("No risk assessment records available.")
        return

    st.success("Building risk assessment loaded successfully.")

    # ========================================================
    # RISK ASSESSMENT KPIs
    # ========================================================

    st.subheader("Risk Assessment Summary")

    coverage = kpis["assessment_coverage_pct"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Selected Buildings",
        f"{kpis['total_buildings']:,}",
        border=True
    )

    col2.metric(
        "Risk Scored Buildings",
        f"{kpis['scored_buildings']:,}",
        border=True
    )

    col3.metric(
        "Assessment Coverage",
        f"{coverage:.2f}%" if coverage is not None else "N/A",
        border=True
    )

    col4.metric(
        "Priority Inspections",
        f"{kpis['priority_inspection_buildings']:,}",
        border=True
    )

    st.divider()

    # ========================================================
    # INSPECTION PRIORITY DISTRIBUTION
    # ========================================================

    st.subheader("Inspection Priority Distribution")

    counts = kpis["priority_counts"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "🔴 Critical",
        f"{counts['Critical']:,}",
        border=True
    )

    col2.metric(
        "🟠 High",
        f"{counts['High']:,}",
        border=True
    )

    col3.metric(
        "🟡 Moderate",
        f"{counts['Moderate']:,}",
        border=True
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "🟢 Low",
        f"{counts['Low']:,}",
        border=True
    )

    col2.metric(
        "⚪ Insufficient Data",
        f"{counts['Insufficient Data']:,}",
        border=True
    )

    col3.metric(
        "⚪ Not Evaluated",
        f"{counts['Not Evaluated']:,}",
        border=True
    )

    st.divider()

    # ========================================================
    # BUILDING RISK RANKING
    # ========================================================

    render_risk_analytics(inventory)
    st.divider()

    render_inspection_ranking(ranking)

    st.divider()

    # ========================================================
    # DATA QUALITY REVIEW
    # ========================================================

    st.subheader("Buildings Requiring Data Review")

    unscored = inventory.loc[
        inventory["composite_risk_score"].isna()
    ]

    if unscored.empty:

        st.info(
            "All selected buildings have available risk scores."
        )

    else:

        review_columns = [
            "building_id",
            "site_id",
            "primaryspaceusage",
            "inspection_priority",
            "risk_assessment_status",
            "assessment_limitation"
        ]

        st.caption(
            f"{len(unscored):,} "
            f"{'building requires' if len(unscored) == 1 else 'buildings require'} "
            "data review "
            "before a composite risk score can be assigned."
        )

        st.dataframe(
            unscored[review_columns],
            width="stretch",
            hide_index=True,
            height=min(450, 36 + 35 * len(unscored)),
            column_config={
                "building_id":
                    st.column_config.TextColumn(
                        "Building ID",
                        width="medium"
                    ),

                "site_id":
                    st.column_config.TextColumn(
                        "Site"
                    ),

                "primaryspaceusage":
                    st.column_config.TextColumn(
                        "Building Type"
                    ),

                "inspection_priority":
                    st.column_config.TextColumn(
                        "Inspection Priority"
                    ),

                "risk_assessment_status":
                    st.column_config.TextColumn(
                        "Assessment Status"
                    ),

                "assessment_limitation":
                    st.column_config.TextColumn(
                        "Assessment Limitation",
                        width="large"
                    ),
            }
        )

    st.warning(
        "Risk scores represent relative engineering inspection "
        "priorities, not confirmed equipment failures or "
        "calibrated failure probabilities."
    )