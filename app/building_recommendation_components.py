"""Building-level engineering inspection recommendations."""

import numpy as np
import streamlit as st

from app.recommendation_service import (
    get_building_recommendations,
)

from app.recommendation_components import (
    render_building_recommendation_cards,
)


def render_building_engineering_recommendations(
    inventory,
    detail,
):
    """Render engineering actions for the selected building."""

    building_id = detail["building_id"]
    assessment = detail["assessment"]

    st.header("Engineering Inspection Recommendations")

    st.caption(
        f"{building_id} | Historical inspection action plan"
    )

    actions = get_building_recommendations(
        inventory,
        building_id,
    )

    # ========================================================
    # ACTION PLAN VALIDATION
    # ========================================================

    if actions.empty:

        raise ValueError(
            "No engineering recommendations available."
        )

    if not actions["building_id"].eq(building_id).all():

        raise ValueError(
            "Recommendation building context mismatch."
        )

    actions = actions.sort_values(
        "action_order"
    ).reset_index(drop=True)

    if actions["action_order"].duplicated().any():

        raise ValueError(
            "Duplicate recommendation action order."
        )

    if not actions["inspection_priority"].eq(
        assessment["inspection_priority"]
    ).all():

        raise ValueError(
            "Recommendation priority mismatch."
        )

    if actions["recommendation"].isna().any():

        raise ValueError(
            "Missing engineering recommendation."
        )

    score_available = assessment["risk_score_available"]

    driver_actions = actions.loc[
        actions["driver_position"].notna()
    ].copy()

    if not score_available and not driver_actions.empty:

        raise ValueError(
            "Unscored buildings cannot have ranked "
            "risk driver recommendations."
        )

    # ========================================================
    # ENGINEERING ACTION OVERVIEW
    # ========================================================

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Recommended Actions",
        len(actions),
    )

    col2.metric(
        "Risk Driver Actions",
        len(driver_actions) if score_available else "N/A",
    )

    col3.metric(
        "Inspection Priority",
        assessment["inspection_priority"],
    )

    if not score_available:

        st.info(
            "Complete the required data quality and assessment "
            "reviews before assigning technical inspection priority."
        )

    elif assessment["confidence_review_required"]:

        st.warning(
            "Assessment confidence must be reviewed before "
            "confirming engineering interventions."
        )

    # ========================================================
    # ENGINEERING RECOMMENDATION CARDS
    # ========================================================

    cards_tab, plan_tab = st.tabs([
        "Engineering Actions",
        "Inspection Action Plan",
    ])

    with cards_tab:

        rendered_actions = (
            render_building_recommendation_cards(
                inventory,
                building_id,
                show_summary=False,
            )
        )

        if len(rendered_actions) != len(actions):

            raise ValueError(
                "Rendered recommendation count mismatch."
            )

    # ========================================================
    # DETAILED INSPECTION ACTION PLAN
    # ========================================================

    with plan_tab:

        st.subheader("Ordered Inspection Action Plan")

        columns = [
            "action_order",
            "action_group",
            "risk_driver",
            "risk_contribution",
            "contribution_share_pct",
            "recommendation",
        ]

        display_data = actions[columns].copy()

        st.dataframe(
            display_data,
            hide_index=True,
            width="stretch",
            column_config={
                "action_order": "Action Order",
                "action_group": "Action Category",
                "risk_driver": "Risk Driver",
                "risk_contribution": (
                    st.column_config.NumberColumn(
                        "Risk Contribution (pts)",
                        format="%.2f",
                    )
                ),
                "contribution_share_pct": (
                    st.column_config.NumberColumn(
                        "Contribution Share (%)",
                        format="%.2f",
                    )
                ),
                "recommendation": (
                    st.column_config.TextColumn(
                        "Engineering Recommendation",
                        width="large",
                    )
                ),
            },
        )

        st.caption(
            "Actions are ordered according to the existing "
            "historical inspection recommendation policy."
        )

    # ========================================================
    # ENGINEERING INTERPRETATION
    # ========================================================

    st.caption(
        "Recommendations are based on historical energy "
        "performance and anomaly risk indicators."
    )

    st.caption(
        "On-site engineering verification is required before "
        "confirming equipment faults, corrective interventions "
        "or potential energy savings."
    )

    st.caption(
        "Recommendations are independent of the selected "
        "operational date range."
    )

    return {
        "building_id": building_id,
        "inspection_priority": (
            assessment["inspection_priority"]
        ),
        "risk_score_available": score_available,
        "recommendation_count": len(actions),
        "driver_recommendation_count": len(driver_actions),
        "confidence_review_required": (
            assessment["confidence_review_required"]
        ),
        "data_review_required": (
            assessment["data_review_required"]
        ),
        "actions": actions,
        "assessment_scope": "Historical Risk Assessment",
    }
