"""
Energy Intelligence
Building Inspection Dashboard Components
"""

import streamlit as st

from app.risk_service import PRIORITY_COLORS


RANKING_COLUMNS = [
    "selected_risk_rank",
    "global_risk_rank",
    "building_id",
    "site_id",
    "primaryspaceusage",
    "composite_risk_score",
    "inspection_priority",
    "primary_risk_driver",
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


def render_inspection_ranking(ranking):
    """Render the selected building inspection ranking."""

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
        "Selected Rank reflects the current selection, "
        "while Global Rank preserves the portfolio ranking."
    )

    display_data = ranking[RANKING_COLUMNS].copy()

    display_data["selected_risk_rank"] = (
        display_data["selected_risk_rank"].astype(int)
    )

    display_data["global_risk_rank"] = (
        display_data["global_risk_rank"].astype(int)
    )

    styled_data = display_data.style.map(
        style_inspection_priority,
        subset=["inspection_priority"]
    )

    st.dataframe(
        styled_data,
        width="stretch",
        hide_index=True,
        height=min(450, 36 + 35 * len(display_data)),
        column_config={
            "selected_risk_rank":
                st.column_config.NumberColumn(
                    "Selected Rank",
                    format="%d",
                    help="Risk rank within the selected buildings."
                ),

            "global_risk_rank":
                st.column_config.NumberColumn(
                    "Global Rank",
                    format="%d",
                    help="Original portfolio-wide risk rank."
                ),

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

            "composite_risk_score":
                st.column_config.ProgressColumn(
                    "Risk Score",
                    min_value=0,
                    max_value=100,
                    format="%.2f",
                    help="Composite engineering risk score (0-100)."
                ),

            "inspection_priority":
                st.column_config.TextColumn(
                    "Inspection Priority"
                ),

            "primary_risk_driver":
                st.column_config.TextColumn(
                    "Primary Risk Driver",
                    width=320,
                    help="Largest contributing indicator to the composite risk score."
                ),
        }
    )

    st.caption(
        f"Displaying {len(display_data):,} scored "
        f"{'building' if len(display_data) == 1 else 'buildings'}. "
        "Unscored buildings are listed separately "
        "in the data review section."
    )
