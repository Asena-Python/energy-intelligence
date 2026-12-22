"""
Energy Intelligence
Building Risk Analytics Dashboard Components
"""

import streamlit as st

from app.risk_analytics_service import (
    calculate_risk_score_summary,
    get_top_risk_buildings,
)

from app.risk_service import PRIORITY_COLORS


# ============================================================
# DISPLAY FORMATTING
# ============================================================

def format_risk_score(value):
    """Format an available risk score for display."""

    return (
        f"{value:.2f}"
        if value is not None
        else "N/A"
    )


# ============================================================
# RISK SCORE KPI CARDS
# ============================================================

def render_risk_score_kpis(inventory):
    """Render descriptive risk score statistics."""

    st.subheader("Risk Score Analytics")

    st.caption(
        "Composite engineering risk scores | Scale: 0-100"
    )

    summary = calculate_risk_score_summary(inventory)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Mean Risk Score",
        format_risk_score(summary["mean_risk_score"]),
        border=True,
        help="Average composite risk score of scored buildings."
    )

    col2.metric(
        "Median Risk Score",
        format_risk_score(summary["median_risk_score"]),
        border=True,
        help="Middle composite risk score of scored buildings."
    )

    col3.metric(
        "Maximum Risk Score",
        format_risk_score(summary["maximum_risk_score"]),
        border=True,
        help="Highest composite risk score in the current selection."
    )

    col4.metric(
        "Scored Buildings",
        f"{summary['scored_buildings']:,}",
        border=True,
        help="Buildings with a valid composite risk score."
    )

    if summary["scored_buildings"] == 0:

        st.info(
            "Risk score statistics are unavailable "
            "because no selected buildings have "
            "a valid composite risk score."
        )

        return summary

    highest = get_top_risk_buildings(
        inventory,
        limit=1
    ).iloc[0]

    score = float(highest["composite_risk_score"])
    priority = str(highest["inspection_priority"])

    priority_color = PRIORITY_COLORS.get(
        priority,
        "#94A3B8"
    )

    with st.container(border=True):

        st.caption("Highest Risk Building")

        st.markdown(
            f"**{highest['building_id']}**"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Composite Risk Score",
            f"{score:.2f} / 100"
        )

        col2.markdown("Inspection Priority")

        col2.markdown(
            f":{get_priority_text_color(priority_color)}"
            f"[**{priority}**]"
        )

        col3.metric(
            "Global Rank",
            f"{int(highest['global_risk_rank']):,}"
        )

        st.progress(score / 100)

    st.caption(
        f"Statistics calculated from "
        f"{summary['scored_buildings']:,} of "
        f"{summary['total_buildings']:,} selected buildings. "
        "Buildings without valid composite risk scores "
        "are excluded."
    )

    return summary


# ============================================================
# PRIORITY TEXT COLOR
# ============================================================

def get_priority_text_color(hex_color):
    """Map the priority palette to Streamlit text colors."""

    color_mapping = {
        "#EF4444": "red",
        "#F97316": "orange",
        "#EAB308": "yellow",
        "#22C55E": "green",
        "#94A3B8": "gray",
    }

    return color_mapping.get(
        hex_color,
        "gray"
    )


# ============================================================
# RISK ANALYTICS DASHBOARD
# ============================================================

from app.risk_charts import (
    create_risk_score_distribution_chart,
    create_top_risk_buildings_chart,
    create_risk_composition_chart,
)

from app.chart_config import PLOTLY_CONFIG


def render_risk_analytics(inventory):
    """Render risk score KPIs and interactive risk analytics."""

    summary = render_risk_score_kpis(inventory)

    if summary["scored_buildings"] == 0:
        return summary

    st.caption(
        "Risk analytics reflect the selected building portfolio "
        "and the fixed historical assessment period."
    )

    distribution_tab, comparison_tab, composition_tab = st.tabs(
        [
            "Risk Score Distribution",
            "Top Risk Buildings",
            "Structural vs. Operational Risk",
        ]
    )

    # --------------------------------------------------------
    # RISK SCORE DISTRIBUTION
    # --------------------------------------------------------

    with distribution_tab:

        st.markdown("#### Portfolio Risk Score Distribution")

        st.caption(
            "Distribution of valid composite risk scores "
            "across the selected building portfolio."
        )

        distribution_fig = (
            create_risk_score_distribution_chart(inventory)
        )

        st.plotly_chart(
            distribution_fig,
            width="stretch",
            theme=None,
            config=PLOTLY_CONFIG,
            key="inspection_risk_distribution"
        )

        distribution_meta = distribution_fig.layout.meta

        st.caption(
            f"Histogram includes "
            f"{distribution_meta['scored_buildings']:,} "
            f"scored buildings. "
            f"{distribution_meta['unscored_buildings']:,} "
            f"unscored buildings are excluded."
        )

        with st.expander("Risk Score Distribution Statistics"):

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Minimum Risk Score",
                format_risk_score(
                    summary["minimum_risk_score"]
                )
            )

            col2.metric(
                "90th Percentile",
                format_risk_score(
                    summary["risk_score_p90"]
                )
            )

            col3.metric(
                "95th Percentile",
                format_risk_score(
                    summary["risk_score_p95"]
                )
            )

            st.caption(
                "Percentiles describe the selected portfolio "
                "and do not represent engineering safety limits."
            )

    # --------------------------------------------------------
    # TOP RISK BUILDINGS
    # --------------------------------------------------------

    with comparison_tab:

        st.markdown("#### Highest-Risk Buildings")

        st.caption(
            "Buildings ranked by composite risk score, "
            "with colors representing inspection priority."
        )

        comparison_limit = st.selectbox(
            "Maximum Buildings to Display",
            options=[5, 10, 20, 30, 50],
            index=2,
            key="inspection_top_risk_limit"
        )

        comparison_fig = create_top_risk_buildings_chart(
            inventory,
            max_buildings=comparison_limit
        )

        st.plotly_chart(
            comparison_fig,
            width="stretch",
            theme=None,
            config=PLOTLY_CONFIG,
            key="inspection_top_risk_chart"
        )

        comparison_meta = comparison_fig.layout.meta

        st.caption(
            f"Displaying "
            f"{comparison_meta['displayed_buildings']:,} "
            f"of {comparison_meta['scored_buildings']:,} "
            f"scored buildings. "
            f"{comparison_meta['omitted_scored_buildings']:,} "
            f"scored buildings are outside the display limit."
        )

    # --------------------------------------------------------
    # STRUCTURAL VS OPERATIONAL RISK
    # --------------------------------------------------------

    with composition_tab:

        st.markdown("#### Building Risk Composition")

        st.caption(
            "Weighted contributions of structural energy "
            "performance and operational consumption anomalies."
        )

        composition_limit = st.selectbox(
            "Maximum Buildings to Display",
            options=[5, 10, 20, 30, 50],
            index=2,
            key="inspection_risk_composition_limit"
        )

        composition_fig = create_risk_composition_chart(
            inventory,
            max_buildings=composition_limit
        )

        composition_meta = composition_fig.layout.meta

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Mean Structural Score",
            format_risk_score(
                composition_meta["mean_structural_score"]
            ),
            help="Unweighted structural risk score on a 0-100 scale.",
            border=True
        )

        col2.metric(
            "Mean Operational Score",
            format_risk_score(
                composition_meta["mean_operational_score"]
            ),
            help="Unweighted operational risk score on a 0-100 scale.",
            border=True
        )

        col3.metric(
            "Mean Composite Score",
            format_risk_score(
                composition_meta["mean_composite_risk_score"]
            ),
            border=True
        )

        st.plotly_chart(
            composition_fig,
            width="stretch",
            theme=None,
            config=PLOTLY_CONFIG,
            key="inspection_risk_composition_chart"
        )

        st.caption(
            f"Displaying "
            f"{composition_meta['displayed_buildings']:,} "
            f"of {composition_meta['scored_buildings']:,} "
            f"scored buildings. "
            f"Portfolio averages include all selected scored "
            f"buildings, regardless of the display limit."
        )

        with st.expander("Risk Composition Methodology"):

            st.markdown(
                """
**Structural Risk — 40%**

- Energy Use Intensity benchmark ratio
- Excess base load
- Peak demand relative to the 99th percentile

**Operational Risk — 60%**

- Consumption anomaly rate
- Critical anomaly rate
- Maximum anomaly event duration
- Absolute consumption deviation ratio
                """
            )

            st.latex(
                r"R_{composite} = "
                r"0.40R_{structural} + "
                r"0.60R_{operational}"
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Mean Structural Contribution",
                format_risk_score(
                    composition_meta[
                        "mean_structural_contribution"
                    ]
                )
            )

            col2.metric(
                "Mean Operational Contribution",
                format_risk_score(
                    composition_meta[
                        "mean_operational_contribution"
                    ]
                )
            )

            st.caption(
                "The stacked bars represent weighted risk "
                "contributions, not raw component scores. "
                "Their sum equals the composite risk score."
            )

            st.info(
                "Risk scores support engineering inspection "
                "prioritization. They are not calibrated failure "
                "probabilities or confirmed equipment faults."
            )

    return summary
