"""Energy Intelligence risk driver dashboard components."""

import pandas as pd
import streamlit as st

from app.chart_config import PLOTLY_CONFIG

from app.risk_driver_service import (
    calculate_risk_driver_summary,
    calculate_indicator_contribution_summary,
)

from app.risk_driver_charts import (
    create_primary_driver_distribution_chart,
    create_indicator_contribution_chart,
    create_dominant_risk_distribution_chart,
)


def format_driver_value(value, decimals=2, suffix=""):
    """Format numeric values while preserving missing information."""

    if value is None or pd.isna(value):
        return "N/A"

    return f"{value:,.{decimals}f}{suffix}"


def render_risk_driver_kpis(inventory):
    """Render portfolio-level risk driver summary metrics."""

    summary = calculate_risk_driver_summary(inventory)

    cols = st.columns(4)

    cols[0].metric(
        "Risk Driver Coverage",
        format_driver_value(
            summary["assessment_coverage_pct"],
            suffix="%"
        ),
        help=(
            "Share of selected buildings with "
            "an available composite risk assessment."
        ),
    )

    cols[1].metric(
        "Mean Primary Driver Share",
        format_driver_value(
            summary["mean_primary_driver_share_pct"],
            suffix="%"
        ),
        help=(
            "Mean contribution share of the largest "
            "risk indicator across scored buildings."
        ),
    )

    cols[2].metric(
        "Mean Top 3 Driver Share",
        format_driver_value(
            summary["mean_top_3_driver_share_pct"],
            suffix="%"
        ),
        help=(
            "Mean combined contribution share of "
            "the three largest risk indicators."
        ),
    )

    cols[3].metric(
        "Mean Identified Drivers",
        format_driver_value(
            summary["mean_identified_driver_count"]
        ),
        help=(
            "Mean number of indicators with positive "
            "risk contributions per scored building."
        ),
    )

    if summary["scored_buildings"] > 0:

        with st.container(border=True):

            st.caption("MOST COMMON PRIMARY RISK DRIVER")

            st.markdown(
                f"### {summary['most_common_primary_driver']}"
            )

            left, right = st.columns(2)

            left.metric(
                "Affected Scored Buildings",
                f"{summary['most_common_primary_driver_count']:,}",
            )

            right.metric(
                "Share of Scored Buildings",
                format_driver_value(
                    summary[
                        "most_common_primary_driver_share_pct"
                    ],
                    suffix="%"
                ),
            )

            st.caption(
                "The primary driver is the largest "
                "contributing indicator for each building. "
                "It is not a confirmed root cause."
            )

    return summary


def render_indicator_contribution_table(inventory):
    """Render detailed portfolio indicator contributions."""

    summary = calculate_indicator_contribution_summary(
        inventory
    )

    columns = [
        "risk_driver",
        "risk_group",
        "base_weight_pct",
        "available_buildings",
        "missing_buildings",
        "coverage_pct",
        "mean_contribution_available",
        "mean_contribution_per_scored_building",
        "total_contribution",
        "portfolio_contribution_share_pct",
    ]

    display_data = summary[columns].copy()

    st.dataframe(
        display_data,
        width="stretch",
        hide_index=True,
        height=290,
        column_config={
            "risk_driver":
                st.column_config.TextColumn(
                    "Risk Driver",
                    width=250,
                ),

            "risk_group":
                st.column_config.TextColumn(
                    "Risk Group",
                    width=240,
                ),

            "base_weight_pct":
                st.column_config.NumberColumn(
                    "Base Weight (%)",
                    format="%.1f",
                ),

            "available_buildings":
                st.column_config.NumberColumn(
                    "Available Buildings",
                    format="%d",
                ),

            "missing_buildings":
                st.column_config.NumberColumn(
                    "Missing Buildings",
                    format="%d",
                ),

            "coverage_pct":
                st.column_config.NumberColumn(
                    "Indicator Coverage (%)",
                    format="%.2f",
                ),

            "mean_contribution_available":
                st.column_config.NumberColumn(
                    "Mean Available Contribution",
                    format="%.2f",
                    help=(
                        "Mean contribution calculated "
                        "only across buildings with "
                        "an available indicator contribution."
                    ),
                ),

            "mean_contribution_per_scored_building":
                st.column_config.NumberColumn(
                    "Mean per Scored Building",
                    format="%.2f",
                    help=(
                        "Total available contribution divided "
                        "by all scored buildings."
                    ),
                ),

            "total_contribution":
                st.column_config.NumberColumn(
                    "Total Risk Points",
                    format="%.2f",
                ),

            "portfolio_contribution_share_pct":
                st.column_config.ProgressColumn(
                    "Portfolio Risk Share (%)",
                    min_value=0,
                    max_value=100,
                    format="%.2f",
                ),
        },
    )

    st.caption(
        "Missing indicator contributions are not "
        "imputed as observed zero-risk contributions. "
        "Available-building and scored-building means "
        "use different denominators."
    )


def render_portfolio_risk_drivers(inventory):
    """Render portfolio risk driver analytics."""

    st.subheader("Energy Risk Drivers")

    st.caption(
        "Identify the main contributors to building "
        "energy risk across the selected portfolio."
    )

    if inventory.empty:

        st.info(
            "No buildings available for "
            "risk driver analysis."
        )

        return

    summary = render_risk_driver_kpis(inventory)

    if summary["scored_buildings"] == 0:

        st.info(
            "No scored buildings available for "
            "risk driver analysis. Review data "
            "availability and assessment limitations."
        )

        return

    st.caption(
        f"Risk driver analytics include "
        f"{summary['scored_buildings']:,} scored buildings. "
        f"{summary['unscored_buildings']:,} unscored "
        "buildings are excluded from contribution charts."
    )

    tabs = st.tabs([
        "Primary Risk Drivers",
        "Indicator Contributions",
        "Dominant Risk Groups",
    ])

    with tabs[0]:

        st.markdown("#### Primary Risk Driver Distribution")

        st.caption(
            "Number of scored buildings for which "
            "each indicator is the largest contributor."
        )

        st.plotly_chart(
            create_primary_driver_distribution_chart(
                inventory
            ),
            width="stretch",
            theme=None,
            config=PLOTLY_CONFIG,
            key="portfolio_primary_risk_drivers",
        )

    with tabs[1]:

        st.markdown("#### Portfolio Risk Indicator Contributions")

        st.caption(
            "Each indicator's share of total composite "
            "risk points across scored buildings."
        )

        st.plotly_chart(
            create_indicator_contribution_chart(
                inventory
            ),
            width="stretch",
            theme=None,
            config=PLOTLY_CONFIG,
            key="portfolio_indicator_contributions",
        )

        with st.expander(
            "Detailed Indicator Contribution Statistics"
        ):

            render_indicator_contribution_table(
                inventory
            )

    with tabs[2]:

        st.markdown("#### Dominant Risk Group Distribution")

        st.caption(
            "Buildings grouped by their largest "
            "weighted structural or operational "
            "risk contribution."
        )

        st.plotly_chart(
            create_dominant_risk_distribution_chart(
                inventory
            ),
            width="stretch",
            theme=None,
            config=PLOTLY_CONFIG,
            key="portfolio_dominant_risk_groups",
        )

        left, right = st.columns(2)

        left.metric(
            "Structural Dominant Buildings",
            f"{summary['structural_dominant_buildings']:,}",
        )

        right.metric(
            "Operational Dominant Buildings",
            f"{summary['operational_dominant_buildings']:,}",
        )

    st.info(
        "Risk drivers represent contributions to "
        "a relative engineering risk score. "
        "They do not establish confirmed equipment "
        "faults, causal relationships, or calibrated "
        "failure probabilities."
    )


def render_building_driver_table(breakdown):
    """Render detailed building-level risk indicator information."""

    columns = [
        "risk_driver",
        "risk_group",
        "raw_value",
        "unit",
        "normalized_score",
        "base_weight_pct",
        "effective_weight_pct",
        "risk_contribution",
        "contribution_share_pct",
        "driver_rank",
        "indicator_status",
    ]

    display_data = breakdown[columns].copy()

    st.dataframe(
        display_data,
        width="stretch",
        hide_index=True,
        height=290,
        column_config={
            "risk_driver":
                st.column_config.TextColumn(
                    "Risk Driver",
                    width=280,
                    pinned=True,
                ),

            "risk_group":
                st.column_config.TextColumn(
                    "Risk Group",
                    width=240,
                ),

            "raw_value":
                st.column_config.NumberColumn(
                    "Raw Value",
                    format="%.4f",
                ),

            "unit":
                st.column_config.TextColumn(
                    "Unit",
                    width=160,
                ),

            "normalized_score":
                st.column_config.NumberColumn(
                    "Normalized Score",
                    format="%.2f",
                ),

            "base_weight_pct":
                st.column_config.NumberColumn(
                    "Base Weight (%)",
                    format="%.2f",
                ),

            "effective_weight_pct":
                st.column_config.NumberColumn(
                    "Effective Weight (%)",
                    format="%.2f",
                ),

            "risk_contribution":
                st.column_config.NumberColumn(
                    "Risk Contribution (pts)",
                    format="%.4f",
                ),

            "contribution_share_pct":
                st.column_config.ProgressColumn(
                    "Contribution Share (%)",
                    min_value=0,
                    max_value=100,
                    format="%.2f",
                ),

            "driver_rank":
                st.column_config.NumberColumn(
                    "Driver Rank",
                    format="%d",
                    help="Rank among the three largest positive contributors.",
                ),

            "indicator_status":
                st.column_config.TextColumn(
                    "Indicator Status",
                    width=180,
                ),
        },
    )

    st.caption(
        "Missing indicators remain unavailable. "
        "Zero contribution represents an available "
        "indicator with no positive risk contribution. "
        "Effective weights may differ from base weights "
        "when indicators are unavailable."
    )


def render_building_risk_drivers(inventory):
    """Render interactive building-level risk driver analytics."""

    from app.risk_driver_service import (
        get_building_driver_breakdown,
    )

    from app.risk_driver_charts import (
        create_building_risk_contribution_chart,
        create_building_risk_share_chart,
    )

    st.subheader("Building Risk Driver Analysis")

    st.caption(
        "Inspect the individual energy indicators "
        "contributing to a building's risk assessment."
    )

    if inventory.empty:

        st.info(
            "No buildings available for "
            "building-level risk driver analysis."
        )

        return

    ordered = inventory.sort_values(
        ["composite_risk_score", "building_id"],
        ascending=[False, True],
        na_position="last",
    )

    building_ids = ordered["building_id"].tolist()

    # Generate a deterministic widget identity for
    # the currently available building population.

    from hashlib import sha256
    import json

    population_signature = sha256(
        json.dumps(
            building_ids,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()[:24]

    selector_key = (
        "inspection_risk_driver_building_"
        + population_signature
    )

    selection_state_key = (
        "inspection_risk_driver_selected_id"
    )

    previous_selection = st.session_state.get(
        selection_state_key
    )

    if previous_selection in building_ids:

        default_index = building_ids.index(
            previous_selection
        )

    else:

        default_index = 0

    if selector_key not in st.session_state:

        st.session_state[selector_key] = (
            building_ids[default_index]
        )

    building_id = st.selectbox(
        "Select Building for Risk Driver Analysis",
        options=building_ids,
        key=selector_key,
        help=(
            "Buildings are ordered by composite "
            "risk score. Unscored buildings "
            "remain available for data review."
        ),
    )

    st.session_state[selection_state_key] = (
        building_id
    )

    selected = inventory.loc[
        inventory["building_id"].eq(building_id)
    ].iloc[0]

    breakdown = get_building_driver_breakdown(
        inventory,
        building_id,
    )

    score = selected["composite_risk_score"]

    with st.container(border=True):

        st.markdown(f"### {building_id}")

        st.caption(
            f"Site: {selected['site_id']} | "
            f"Building Type: {selected['primaryspaceusage']}"
        )

        cols = st.columns(4)

        cols[0].metric(
            "Composite Risk Score",
            format_driver_value(score),
        )

        cols[1].metric(
            "Inspection Priority",
            str(selected["inspection_priority"]),
        )

        cols[2].metric(
            "Global Risk Rank",
            format_driver_value(
                selected["global_risk_rank"],
                decimals=0,
            ),
        )

        cols[3].metric(
            "Indicator Coverage",
            format_driver_value(
                selected["normalized_indicator_coverage_pct"],
                suffix="%",
            ),
        )

        st.caption(
            f"Assessment Status: "
            f"{selected['risk_assessment_status']}"
        )

    if pd.isna(score):

        st.info(
            "This building does not have an available "
            "composite risk score. Risk contribution "
            "charts cannot be generated."
        )

        limitation = selected.get(
            "assessment_limitation"
        )

        if pd.notna(limitation) and str(limitation).strip():

            st.warning(str(limitation))

        with st.expander(
            "Available Indicator Data",
            expanded=True,
        ):

            render_building_driver_table(breakdown)

        return

    st.markdown("#### Main Energy Risk Drivers")

    driver_columns = st.columns(3)

    for col, level, title in zip(
        driver_columns,
        ["primary", "secondary", "tertiary"],
        [
            "Primary Risk Driver",
            "Secondary Risk Driver",
            "Tertiary Risk Driver",
        ],
    ):

        label = selected[f"{level}_risk_driver"]

        contribution = selected[
            f"{level}_risk_contribution"
        ]

        with col:

            with st.container(border=True):

                st.caption(title)

                if pd.isna(label):

                    st.markdown("**N/A**")

                    st.caption(
                        "No additional positive risk driver."
                    )

                else:

                    st.markdown(f"**{label}**")

                    st.metric(
                        "Risk Contribution",
                        format_driver_value(
                            contribution,
                            suffix=" pts",
                        ),
                    )

                    st.caption(
                        "Share of composite risk score: "
                        + format_driver_value(
                            float(contribution)
                            / float(score) * 100,
                            suffix="%",
                        )
                    )

    left, right = st.columns(2)

    left.metric(
        "Primary Driver Share",
        format_driver_value(
            selected["primary_driver_share_pct"],
            suffix="%",
        ),
    )

    right.metric(
        "Top 3 Driver Share",
        format_driver_value(
            selected["top_3_driver_share_pct"],
            suffix="%",
        ),
    )

    st.caption(
        f"Dominant Risk Group: "
        f"{selected['dominant_risk_group']}"
    )

    tabs = st.tabs([
        "Risk Contribution Points",
        "Risk Contribution Share",
        "Detailed Indicator Breakdown",
    ])

    with tabs[0]:

        st.caption(
            "Weighted indicator contributions "
            "that sum to the composite risk score."
        )

        st.plotly_chart(
            create_building_risk_contribution_chart(
                inventory,
                building_id,
            ),
            width="stretch",
            theme=None,
            config=PLOTLY_CONFIG,
            key="building_risk_contribution_points",
        )

    with tabs[1]:

        st.caption(
            "Percentage contribution of each "
            "indicator to the building's risk score."
        )

        st.plotly_chart(
            create_building_risk_share_chart(
                inventory,
                building_id,
            ),
            width="stretch",
            theme=None,
            config=PLOTLY_CONFIG,
            key="building_risk_contribution_share",
        )

    with tabs[2]:

        render_building_driver_table(breakdown)

    missing_count = int(
        breakdown["risk_contribution"].isna().sum()
    )

    if missing_count > 0:

        st.warning(
            f"{missing_count} of 7 risk indicators "
            "have unavailable contributions. "
            "Review the assessment limitations."
        )

    limitation = selected.get("assessment_limitation")

    if pd.notna(limitation) and str(limitation).strip():

        st.caption(
            f"Assessment Limitation: {limitation}"
        )

    st.info(
        "Risk driver rankings indicate the largest "
        "contributors to the calculated risk score. "
        "Engineering inspection is required to "
        "establish actual root causes."
    )
