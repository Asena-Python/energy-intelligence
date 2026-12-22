"""
Energy Intelligence
Building Inspection Dashboard Components
"""

import streamlit as st

from app.risk_service import PRIORITY_COLORS
from app.risk_driver_service import RISK_GROUP_COLORS


RANKING_COLUMNS = [
    "selected_risk_rank",
    "global_risk_rank",
    "building_id",
    "composite_risk_score",
    "inspection_priority",
    "primary_risk_driver",
    "primary_driver_share_pct",
    "top_3_driver_share_pct",
    "dominant_risk_group",
    "site_id",
    "primaryspaceusage",
]


def style_inspection_priority(value):
    """Apply the inspection priority color."""

    color = PRIORITY_COLORS.get(
        value,
        "#94A3B8"
    )

    return (
        f"color: {color}; "
        "font-weight: 600;"
    )


def style_dominant_risk_group(value):
    """Apply the structural or operational risk color."""

    color = RISK_GROUP_COLORS.get(
        value,
        "#94A3B8"
    )

    return (
        f"color: {color}; "
        "font-weight: 600;"
    )


def render_inspection_ranking(ranking):
    """Render the enhanced building inspection ranking."""

    st.subheader("Building Risk Ranking")

    if ranking.empty:

        st.info(
            "No risk scores available for the "
            "selected buildings."
        )

        return

    missing_columns = [
        col for col in RANKING_COLUMNS
        if col not in ranking.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing ranking columns: {missing_columns}"
        )

    st.caption(
        "Buildings are ordered by composite risk score. "
        "Selected Rank reflects the current portfolio "
        "selection, while Global Rank preserves "
        "the original portfolio ranking."
    )

    display_data = ranking[RANKING_COLUMNS].copy()

    display_data["selected_risk_rank"] = (
        display_data["selected_risk_rank"].astype(int)
    )

    display_data["global_risk_rank"] = (
        display_data["global_risk_rank"].astype(int)
    )

    styled_data = (
        display_data.style
        .map(
            style_inspection_priority,
            subset=["inspection_priority"]
        )
        .map(
            style_dominant_risk_group,
            subset=["dominant_risk_group"]
        )
    )

    st.dataframe(
        styled_data,
        width="stretch",
        hide_index=True,
        height=min(
            450,
            36 + 35 * len(display_data)
        ),
        column_config={
            "selected_risk_rank":
                st.column_config.NumberColumn(
                    "Selected Rank",
                    width=95,
                    format="%d",
                    help=(
                        "Risk rank within the "
                        "selected portfolio."
                    ),
                ),

            "global_risk_rank":
                st.column_config.NumberColumn(
                    "Global Rank",
                    width=90,
                    format="%d",
                    help=(
                        "Original portfolio-wide "
                        "risk rank."
                    ),
                ),

            "building_id":
                st.column_config.TextColumn(
                    "Building ID",
                    width=220,
                    pinned=True,
                ),

            "composite_risk_score":
                st.column_config.ProgressColumn(
                    "Risk Score",
                    width=120,
                    min_value=0,
                    max_value=100,
                    format="%.2f",
                    help=(
                        "Composite engineering "
                        "risk score (0-100)."
                    ),
                ),

            "inspection_priority":
                st.column_config.TextColumn(
                    "Inspection Priority",
                    width=145,
                ),

            "primary_risk_driver":
                st.column_config.TextColumn(
                    "Primary Risk Driver",
                    width=280,
                    help=(
                        "Largest contributing indicator "
                        "to the composite risk score. "
                        "Not a confirmed root cause."
                    ),
                ),

            "primary_driver_share_pct":
                st.column_config.ProgressColumn(
                    "Primary Driver Share (%)",
                    width=165,
                    min_value=0,
                    max_value=100,
                    format="%.2f",
                    help=(
                        "Percentage of the composite "
                        "risk score explained by "
                        "the primary indicator."
                    ),
                ),

            "top_3_driver_share_pct":
                st.column_config.ProgressColumn(
                    "Top 3 Driver Share (%)",
                    width=165,
                    min_value=0,
                    max_value=100,
                    format="%.2f",
                    help=(
                        "Combined contribution share "
                        "of the three largest "
                        "positive risk indicators."
                    ),
                ),

            "dominant_risk_group":
                st.column_config.TextColumn(
                    "Dominant Risk Group",
                    width=240,
                    help=(
                        "Risk group with the largest "
                        "weighted contribution to "
                        "the composite score."
                    ),
                ),

            "site_id":
                st.column_config.TextColumn(
                    "Site",
                    width=100,
                ),

            "primaryspaceusage":
                st.column_config.TextColumn(
                    "Building Type",
                    width=150,
                ),
        },
    )

    st.caption(
        f"Displaying {len(display_data):,} scored "
        f"{'building' if len(display_data) == 1 else 'buildings'}. "
        "Unscored buildings are listed separately "
        "in the data review section."
    )

    st.caption(
        "Scroll horizontally to explore additional "
        "risk driver statistics. Building ID remains "
        "visible during horizontal navigation."
    )
