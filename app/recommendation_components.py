"""Streamlit components for engineering inspection recommendations."""

import pandas as pd
import streamlit as st

from app.recommendation_service import (
    calculate_recommendation_summary,
    calculate_recommendation_distribution,
)


def format_recommendation_value(
    value,
    decimals=0,
    suffix="",
):
    """Format recommendation metrics consistently."""

    if value is None or pd.isna(value):
        return "N/A"

    return f"{value:,.{decimals}f}{suffix}"


def render_recommendation_kpis(inventory):
    """Render portfolio-level recommendation metrics."""

    summary = calculate_recommendation_summary(inventory)

    if summary["total_buildings"] == 0:

        st.info(
            "No buildings are available for "
            "engineering recommendation analysis."
        )

        return summary

    columns = st.columns(4)

    with columns[0]:

        st.metric(
            "Recommendation Coverage",
            format_recommendation_value(
                summary["recommendation_coverage_pct"],
                decimals=2,
                suffix="%",
            ),
        )

        st.caption(
            f"{summary['buildings_with_recommendations']:,} "
            f"of {summary['total_buildings']:,} buildings"
        )

    with columns[1]:

        st.metric(
            "Total Recommended Actions",
            format_recommendation_value(
                summary["total_recommended_actions"]
            ),
        )

        st.caption(
            f"{summary['unique_recommended_actions']:,} "
            "unique engineering actions"
        )

    with columns[2]:

        st.metric(
            "Priority Inspection Buildings",
            format_recommendation_value(
                summary["priority_inspection_buildings"]
            ),
        )

        st.caption(
            f"{summary['critical_buildings']:,} Critical | "
            f"{summary['high_risk_buildings']:,} High"
        )

    with columns[3]:

        st.metric(
            "Data Quality Review",
            format_recommendation_value(
                summary["data_quality_review_buildings"]
            ),
        )

        st.caption("Buildings without risk scores")

    secondary_columns = st.columns(2)

    with secondary_columns[0]:

        st.metric(
            "Mean Actions per Building",
            format_recommendation_value(
                summary["mean_actions_per_building"],
                decimals=2,
            ),
        )

        st.caption(
            "Average number of recommended actions "
            "per selected building."
        )

    with secondary_columns[1]:

        st.metric(
            "Assessment Confidence Review",
            format_recommendation_value(
                summary["buildings_with_confidence_actions"]
            ),
        )

        st.caption(
            "Buildings requiring verification of "
            "flagged assessment limitations."
        )

    st.caption(
        "Recommendation counts represent suggested "
        "engineering and data review actions, "
        "not confirmed equipment faults."
    )

    return summary


def render_recommendation_statistics(inventory):
    """Render detailed engineering recommendation statistics."""

    distribution = calculate_recommendation_distribution(
        inventory
    )

    if distribution.empty:

        st.info(
            "No recommendation statistics are available "
            "for the selected buildings."
        )

        return distribution

    st.markdown("#### Detailed Recommendation Statistics")

    st.caption(
        "Each row represents a distinct recommended action. "
        "A building may appear in multiple recommendation groups."
    )

    display = distribution.copy()

    display["risk_driver"] = (
        display["risk_driver"].fillna("Not Applicable")
    )

    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        height=min(560, 38 + 35 * len(display)),
        column_config={

            "recommendation": st.column_config.TextColumn(
                "Engineering Recommendation",
                width="large",
                pinned=True,
                help="Original engineering recommendation.",
            ),

            "action_group": st.column_config.TextColumn(
                "Action Group",
                width="medium",
            ),

            "risk_driver": st.column_config.TextColumn(
                "Risk Driver",
                width="medium",
            ),

            "building_count": st.column_config.NumberColumn(
                "Buildings",
                format="%d",
            ),

            "portfolio_share_pct":
                st.column_config.ProgressColumn(
                    "Portfolio Share",
                    min_value=0,
                    max_value=100,
                    format="%.2f%%",
                    help=(
                        "Percentage of selected buildings "
                        "receiving this recommendation."
                    ),
                ),

            "action_share_pct":
                st.column_config.ProgressColumn(
                    "Action Share",
                    min_value=0,
                    max_value=100,
                    format="%.2f%%",
                    help=(
                        "Percentage of all recommended actions "
                        "represented by this recommendation."
                    ),
                ),

            "critical_buildings":
                st.column_config.NumberColumn(
                    "Critical Buildings",
                    format="%d",
                ),

            "high_risk_buildings":
                st.column_config.NumberColumn(
                    "High Priority Buildings",
                    format="%d",
                ),

            "priority_inspection_buildings":
                st.column_config.NumberColumn(
                    "Priority Inspections",
                    format="%d",
                ),
        },
    )

    st.caption(
        "Portfolio shares may sum to more than 100% because "
        "a building can receive multiple recommendations. "
        "Action shares sum to 100% before rounding."
    )

    return distribution



from app.chart_config import PLOTLY_CONFIG

from app.recommendation_charts import (
    create_recommendation_composition_chart,
    create_driver_recommendation_chart,
)


def render_portfolio_recommendations(inventory):
    """Render the complete portfolio recommendation section."""

    st.subheader("Engineering Inspection Recommendations")

    st.caption(
        "Risk-based engineering actions for "
        "the selected building portfolio."
    )

    summary = render_recommendation_kpis(inventory)

    if summary["total_buildings"] == 0:
        return

    if summary["scored_buildings"] == 0:

        st.info(
            "No scored buildings are available. "
            "Recommendations are limited to data quality review."
        )

    composition_tab, drivers_tab, statistics_tab = st.tabs([
        "Action Composition",
        "Risk Driver Recommendations",
        "Detailed Statistics",
    ])

    with composition_tab:

        fig = create_recommendation_composition_chart(
            inventory
        )

        st.plotly_chart(
            fig,
            width="stretch",
            config=PLOTLY_CONFIG,
            key="portfolio_recommendation_composition",
        )

        st.caption(
            "Action shares are calculated using the total "
            "number of recommended actions, not building counts."
        )

    with drivers_tab:

        if summary["risk_driver_actions"] > 0:

            fig = create_driver_recommendation_chart(
                inventory
            )

            st.plotly_chart(
                fig,
                width="stretch",
                config=PLOTLY_CONFIG,
                key="portfolio_driver_recommendations",
            )

            st.caption(
                "Blue: Structural Energy Performance | "
                "Turquoise: Operational Anomaly Risk"
            )

            st.caption(
                "Counts represent buildings receiving each "
                "risk driver recommendation. "
                "A building may receive multiple recommendations."
            )

        else:

            st.info(
                "No risk driver recommendations are available "
                "for the selected buildings."
            )

    with statistics_tab:

        render_recommendation_statistics(inventory)

    st.warning(
        "Engineering recommendations support inspection "
        "planning and do not represent confirmed equipment "
        "faults. Verify meter accuracy, operating conditions "
        "and assessment limitations before taking action."
    )



from app.recommendation_service import (
    get_building_recommendations,
)


def render_building_recommendation_cards(
    inventory,
    building_id,
    *,
    show_summary=True,
):
    """Render engineering actions for a selected building."""

    actions = get_building_recommendations(
        inventory,
        building_id,
    )

    building = inventory.loc[
        inventory["building_id"].eq(building_id)
    ].iloc[0]

    if show_summary:
        st.markdown(f"### {building_id}")

        st.caption(
            f"{building['site_id']} | "
            f"{building['primaryspaceusage']}"
        )

        columns = st.columns(3)

        with columns[0]:

            st.metric(
                "Composite Risk Score",
                format_recommendation_value(
                    building["composite_risk_score"],
                    decimals=2,
                ),
            )

        with columns[1]:

            st.metric(
                "Inspection Priority",
                building["inspection_priority"],
            )

        with columns[2]:

            st.metric(
                "Recommended Actions",
                format_recommendation_value(len(actions)),
            )

        st.caption(
            f"Assessment Status: "
            f"{building['risk_assessment_status']}"
        )

    if pd.isna(building["composite_risk_score"]):

        st.info(
            "A composite risk score is unavailable. "
            "Recommendations are limited to data quality review."
        )

        st.markdown("#### Data Quality Action")

        for _, action in actions.iterrows():

            with st.container(border=True):

                st.write(action["recommendation"])

        st.warning(
            f"Assessment Limitation: "
            f"{building['assessment_limitation']}"
        )

        return actions

    general = actions.loc[
        actions["action_group"]
        .eq("General Inspection Action")
    ]

    st.markdown("#### General Inspection Action")

    for _, action in general.iterrows():

        with st.container(border=True):

            st.write(action["recommendation"])

    drivers = actions.loc[
        actions["action_group"]
        .eq("Risk Driver Recommendation")
    ]

    if not drivers.empty:

        st.markdown("#### Risk Driver Recommendations")

        for _, action in drivers.iterrows():

            with st.container(border=True):

                st.caption(
                    f"{action['driver_position']} Risk Driver"
                )

                st.markdown(
                    f"**{action['risk_driver']}**"
                )

                st.caption(action["risk_group"])

                columns = st.columns(2)

                with columns[0]:

                    st.metric(
                        "Risk Contribution",
                        format_recommendation_value(
                            action["risk_contribution"],
                            decimals=2,
                            suffix=" pts",
                        ),
                    )

                with columns[1]:

                    st.metric(
                        "Contribution Share",
                        format_recommendation_value(
                            action["contribution_share_pct"],
                            decimals=2,
                            suffix="%",
                        ),
                    )

                st.progress(
                    float(action["contribution_share_pct"])
                    / 100
                )

                st.write(action["recommendation"])

    confidence = actions.loc[
        actions["action_group"]
        .eq("Assessment Confidence")
    ]

    if not confidence.empty:

        st.markdown("#### Assessment Confidence")

        st.warning(
            str(building["assessment_limitation"])
        )

        for _, action in confidence.iterrows():

            st.write(action["recommendation"])

    st.caption(
        "Risk contributions represent components of "
        "the composite inspection risk score. "
        "They are not probabilities of equipment failure."
    )

    return actions



import hashlib
import json


def render_building_recommendations(inventory):
    """Render building selection and engineering recommendations."""

    st.subheader("Building Engineering Recommendations")

    st.caption(
        "Select a building to review its recommended "
        "engineering inspection and data quality actions."
    )

    if inventory.empty:

        st.info(
            "No buildings match the selected filters."
        )

        return

    ordered = inventory.sort_values(
        ["composite_risk_score", "building_id"],
        ascending=[False, True],
        na_position="last",
    )

    building_ids = ordered["building_id"].tolist()

    selection_state_key = (
        "inspection_recommendation_selected_id"
    )

    selector_key = (
        "inspection_recommendation_building_"
        + hashlib.sha256(
            json.dumps(
                building_ids,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()[:24]
    )

    previous_selection = st.session_state.get(
        selection_state_key
    )

    default_selection = (
        previous_selection
        if previous_selection in building_ids
        else building_ids[0]
    )

    if selector_key not in st.session_state:

        st.session_state[selector_key] = (
            default_selection
        )

    selected_building = st.selectbox(
        "Select Building for Engineering Recommendations",
        options=building_ids,
        key=selector_key,
        help=(
            "Available buildings reflect the current "
            "portfolio and inspection priority filters."
        ),
    )

    st.session_state[selection_state_key] = (
        selected_building
    )

    st.caption(
        f"{len(building_ids):,} buildings available "
        "for recommendation analysis."
    )

    render_building_recommendation_cards(
        inventory,
        selected_building,
    )

    st.warning(
        "Recommended actions require engineering "
        "verification before implementation. "
        "They do not represent confirmed equipment faults."
    )

    return selected_building



from app.recommendation_service import (
    get_inspection_action_plan,
    get_data_quality_action_plan,
)


def render_inspection_action_plan(inventory):
    """Render the prioritized engineering inspection plan."""

    plan = get_inspection_action_plan(inventory)

    st.markdown("#### Priority Inspection Action Plan")

    st.caption(
        "Engineering inspection candidates ranked by "
        "composite risk score within the selected buildings."
    )

    if plan.empty:

        st.info(
            "No Critical or High priority buildings "
            "match the selected filters."
        )

        return plan

    critical_count = int(
        plan["inspection_priority"].eq("Critical").sum()
    )

    high_count = int(
        plan["inspection_priority"].eq("High").sum()
    )

    partial_count = int(
        plan["risk_assessment_status"]
        .eq("Partial Assessment").sum()
    )

    columns = st.columns(4)

    columns[0].metric(
        "Inspection Candidates",
        f"{len(plan):,}",
    )

    columns[1].metric(
        "Critical Priority",
        f"{critical_count:,}",
    )

    columns[2].metric(
        "High Priority",
        f"{high_count:,}",
    )

    columns[3].metric(
        "Recommended Actions",
        f"{plan['recommendation_count'].sum():,}",
    )

    display_columns = [
        "action_plan_rank",
        "global_risk_rank",
        "building_id",
        "site_id",
        "primaryspaceusage",
        "composite_risk_score",
        "inspection_priority",
        "risk_assessment_status",
        "primary_risk_driver",
        "general_inspection_action",
        "engineering_recommendations",
        "recommendation_count",
        "assessment_limitation",
    ]

    display = plan.loc[:, display_columns].copy()

    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        height=min(560, 38 + 35 * len(display)),
        column_config={

            "action_plan_rank":
                st.column_config.NumberColumn(
                    "Action Plan Rank",
                    format="%d",
                ),

            "global_risk_rank":
                st.column_config.NumberColumn(
                    "Global Risk Rank",
                    format="%d",
                ),

            "building_id":
                st.column_config.TextColumn(
                    "Building ID",
                    width="medium",
                    pinned=True,
                ),

            "site_id":
                st.column_config.TextColumn(
                    "Site",
                ),

            "primaryspaceusage":
                st.column_config.TextColumn(
                    "Building Type",
                ),

            "composite_risk_score":
                st.column_config.ProgressColumn(
                    "Risk Score",
                    min_value=0,
                    max_value=100,
                    format="%.2f",
                ),

            "inspection_priority":
                st.column_config.TextColumn(
                    "Inspection Priority",
                ),

            "risk_assessment_status":
                st.column_config.TextColumn(
                    "Assessment Status",
                ),

            "primary_risk_driver":
                st.column_config.TextColumn(
                    "Primary Risk Driver",
                    width="medium",
                ),

            "general_inspection_action":
                st.column_config.TextColumn(
                    "General Inspection Action",
                    width="large",
                ),

            "engineering_recommendations":
                st.column_config.TextColumn(
                    "Engineering Recommendations",
                    width="large",
                ),

            "recommendation_count":
                st.column_config.NumberColumn(
                    "Actions",
                    format="%d",
                ),

            "assessment_limitation":
                st.column_config.TextColumn(
                    "Assessment Limitation",
                    width="large",
                ),
        },
    )

    st.caption(
        "Action plan ranks reflect the current selection. "
        "Global risk ranks retain their original "
        "portfolio positions."
    )

    if partial_count > 0:

        st.warning(
            f"{partial_count:,} inspection candidates "
            "have partial risk assessments. "
            "Verify missing risk indicators before "
            "confirming engineering actions."
        )

    st.caption(
        "Inspection candidates represent relative "
        "engineering priorities, not confirmed faults."
    )

    return plan



def render_data_quality_action_plan(inventory):
    """Render data quality actions for unscored buildings."""

    plan = get_data_quality_action_plan(inventory)

    st.markdown("#### Data Quality Action Plan")

    st.caption(
        "Data review actions for buildings without "
        "a composite inspection risk score."
    )

    if plan.empty:

        st.info(
            "No buildings requiring data quality review "
            "match the selected filters."
        )

        return plan

    insufficient_count = int(
        plan["inspection_priority"]
        .eq("Insufficient Data").sum()
    )

    not_evaluated_count = int(
        plan["inspection_priority"]
        .eq("Not Evaluated").sum()
    )

    columns = st.columns(4)

    columns[0].metric(
        "Buildings Requiring Data Review",
        f"{len(plan):,}",
    )

    columns[1].metric(
        "Insufficient Data",
        f"{insufficient_count:,}",
    )

    columns[2].metric(
        "Not Evaluated",
        f"{not_evaluated_count:,}",
    )

    columns[3].metric(
        "Recommended Data Actions",
        f"{plan['recommendation_count'].sum():,}",
    )

    st.caption(
        f"Insufficient Data: "
        f"{insufficient_count / len(plan) * 100:.2f}% | "
        f"Not Evaluated: "
        f"{not_evaluated_count / len(plan) * 100:.2f}%"
    )

    display_columns = [
        "building_id",
        "site_id",
        "primaryspaceusage",
        "inspection_priority",
        "risk_assessment_status",
        "general_inspection_action",
        "engineering_recommendations",
        "recommendation_count",
        "assessment_limitation",
    ]

    display = plan.loc[:, display_columns].copy()

    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        height=min(560, 38 + 35 * len(display)),
        column_config={

            "building_id":
                st.column_config.TextColumn(
                    "Building ID",
                    width="medium",
                    pinned=True,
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
                    width="medium",
                ),

            "risk_assessment_status":
                st.column_config.TextColumn(
                    "Assessment Status",
                    width="medium",
                ),

            "general_inspection_action":
                st.column_config.TextColumn(
                    "General Review Action",
                    width="large",
                ),

            "engineering_recommendations":
                st.column_config.TextColumn(
                    "Data Quality Recommendation",
                    width="large",
                ),

            "recommendation_count":
                st.column_config.NumberColumn(
                    "Actions",
                    format="%d",
                ),

            "assessment_limitation":
                st.column_config.TextColumn(
                    "Assessment Limitation",
                    width="large",
                ),
        },
    )

    st.warning(
        "Unscored buildings must not be interpreted "
        "as low-risk buildings. Complete data quality "
        "reviews before assigning inspection priorities."
    )

    st.caption(
        "Buildings are grouped by assessment category "
        "and site. The displayed order does not "
        "represent an engineering risk ranking."
    )

    return plan



def render_recommendation_action_plans(inventory):
    """Render integrated engineering and data quality action plans."""

    st.subheader("Engineering Inspection Action Plans")

    st.caption(
        "Prioritized engineering inspections and separate "
        "data quality actions for the selected buildings."
    )

    if inventory.empty:

        st.info(
            "No buildings match the selected filters."
        )

        return

    inspection_tab, data_quality_tab = st.tabs([
        "Priority Inspection Plan",
        "Data Quality Action Plan",
    ])

    with inspection_tab:

        inspection_plan = render_inspection_action_plan(
            inventory
        )

    with data_quality_tab:

        data_quality_plan = render_data_quality_action_plan(
            inventory
        )

    st.caption(
        "Engineering inspection priorities and data quality "
        "review requirements are separate decision categories. "
        "All actions require appropriate engineering verification."
    )

    return inspection_plan, data_quality_plan
