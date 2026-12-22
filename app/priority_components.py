"""Streamlit inspection priority classification components."""

import streamlit as st

from app.priority_service import (
    calculate_priority_summary,
    get_priority_classification_rules,
    load_classification_config,
)

from app.priority_charts import (
    create_priority_distribution_chart,
)

from app.chart_config import (
    PLOTLY_CONFIG,
    apply_chart_style,
)


def format_percentage(value):
    """Format optional percentage values."""

    return (
        f"{value:.2f}%"
        if value is not None
        else "N/A"
    )


def render_priority_distribution(inventory):
    """Render the selected portfolio priority distribution."""

    st.subheader("Inspection Priority Distribution")

    if inventory.empty:
        st.info(
            "No buildings available for priority analysis."
        )
        return None

    summary = calculate_priority_summary(inventory)

    st.caption(
        f"Selected portfolio: "
        f"{summary['total_buildings']:,} buildings | "
        "All six inspection priority categories"
    )

    fig = create_priority_distribution_chart(inventory)
    fig = apply_chart_style(fig)

    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        config=PLOTLY_CONFIG,
        key="inspection_priority_distribution",
    )

    st.caption(
        "Percentages are calculated from all selected "
        "buildings, including buildings without valid "
        "composite risk scores."
    )

    return summary


def render_priority_assessment_summary(inventory):
    """Display inspection priority and assessment completeness."""

    summary = calculate_priority_summary(inventory)

    if summary["total_buildings"] == 0:
        st.info("No buildings available for assessment.")
        return summary

    st.subheader("Inspection & Assessment Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Priority Inspection Candidates",
        f"{summary['priority_inspection_buildings']:,}",
        border=True,
        help=(
            "Buildings classified as Critical or High."
        ),
    )

    col2.metric(
        "Complete Assessments",
        f"{summary['complete_assessments']:,}",
        border=True,
        help=(
            "Buildings with complete risk assessments."
        ),
    )

    col3.metric(
        "Partial Assessments",
        f"{summary['partial_assessments']:,}",
        border=True,
        help=(
            "Scored buildings with incomplete risk indicators."
        ),
    )

    st.caption(
        "Priority inspection candidates represent "
        f"{format_percentage(summary['priority_inspection_share_pct'])} "
        "of all selected buildings and "
        f"{format_percentage(summary['priority_inspection_scored_share_pct'])} "
        "of selected scored buildings."
    )

    partial_count = summary[
        "priority_inspection_partial_assessments"
    ]

    if partial_count > 0:

        st.warning(
            f"{partial_count:,} priority inspection "
            f"{'candidate has' if partial_count == 1 else 'candidates have'} "
            "a partial risk assessment. Verify missing "
            "indicators alongside the recommended "
            "engineering inspection."
        )

    unscored_count = summary["unscored_buildings"]

    if unscored_count > 0:

        st.info(
            f"{unscored_count:,} selected "
            f"{'building has' if unscored_count == 1 else 'buildings have'} "
            "no valid composite risk score. These buildings "
            "require data review and must not be interpreted "
            "as low-risk buildings."
        )

    return summary


def format_score_interval(row):
    """Format classification boundaries for display only."""

    if not row["score_required"]:
        return "No valid score"

    lower = row["minimum_score"]
    upper = row["maximum_score"]

    upper_operator = (
        "<=" if row["upper_bound_inclusive"] else "<"
    )

    return (
        f"{lower:.6f} <= score "
        f"{upper_operator} {upper:.6f}"
    )


def render_priority_methodology():
    """Explain the original fitted classification methodology."""

    config = load_classification_config()
    rules = get_priority_classification_rules()

    with st.expander(
        "Inspection Priority Classification & Methodology",
        expanded=False,
    ):

        st.markdown(
            "#### Classification Method"
        )

        st.markdown(
            f"**{config['method']}**"
        )

        st.caption(
            "Reference population: "
            f"{config['fit_population_count']:,} "
            "scored buildings | Composite risk score: 0-100"
        )

        st.markdown(
            "Priority categories are assigned using fixed "
            "thresholds fitted to the original scored "
            "building population."
        )

        quantiles = config["quantiles"]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Moderate Threshold",
            f"{config['thresholds']['moderate_threshold']:.6f}",
            help=(
                f"Reference quantile: "
                f"{quantiles['moderate_threshold']:.0%}"
            ),
        )

        col2.metric(
            "High Threshold",
            f"{config['thresholds']['high_threshold']:.6f}",
            help=(
                f"Reference quantile: "
                f"{quantiles['high_threshold']:.0%}"
            ),
        )

        col3.metric(
            "Critical Threshold",
            f"{config['thresholds']['critical_threshold']:.6f}",
            help=(
                f"Reference quantile: "
                f"{quantiles['critical_threshold']:.0%}"
            ),
        )

        st.divider()

        st.markdown(
            "#### Classification Rules & Engineering Actions"
        )

        for row in rules.to_dict(orient="records"):

            priority = row["inspection_priority"]
            color = row["priority_color"]

            with st.container(border=True):

                left, right = st.columns([2, 3])

                with left:

                    st.markdown(
                        f":{_streamlit_priority_color(priority)}"
                        f"[**{priority}**]"
                    )

                    st.caption(
                        format_score_interval(row)
                    )

                with right:

                    st.markdown(
                        row["inspection_action"]
                    )

                    if row["priority_inspection_required"]:
                        st.caption(
                            "Priority engineering inspection"
                        )

        st.caption(
            "Displayed score boundaries are rounded to six "
            "decimal places for readability. Classification "
            "uses the original full-precision thresholds."
        )

        st.divider()

        st.markdown("#### Methodology Limitations")

        st.markdown(
            "- Classification thresholds are relative to "
            "the original reference population.\n"
            "- Thresholds remain fixed when dashboard "
            "filters change.\n"
            "- Risk scores are not calibrated probabilities "
            "of equipment failure.\n"
            "- Classification thresholds are not validated "
            "electrical or operational safety limits.\n"
            "- Missing risk scores do not indicate low risk.\n"
            "- Engineering inspection is required to "
            "confirm the underlying cause."
        )

        st.info(
            "Use these classifications as decision-support "
            "indicators for engineering inspection and "
            "maintenance planning."
        )


def _streamlit_priority_color(priority):
    """Map priority categories to supported Streamlit colors."""

    return {
        "Critical": "red",
        "High": "orange",
        "Moderate": "yellow",
        "Low": "green",
        "Insufficient Data": "gray",
        "Not Evaluated": "gray",
    }.get(priority, "gray")
