"""Interactive inspection priority filtering components."""

import streamlit as st

from app.risk_service import PRIORITY_LEVELS

from app.priority_filter_service import (
    get_priority_filter_presets,
    normalize_selected_priorities,
    filter_inventory_by_priority,
    calculate_priority_filter_summary,
)


PRIORITY_FILTER_KEY = "inspection_priority_filter_selection"


def apply_priority_preset(preset_name):
    """Apply a predefined priority selection."""

    presets = get_priority_filter_presets()

    if preset_name not in presets:
        raise ValueError(
            f"Unknown priority preset: {preset_name}"
        )

    st.session_state[PRIORITY_FILTER_KEY] = (
        presets[preset_name]
    )


def render_priority_filter(inventory):
    """Render local priority filters and return matching buildings."""

    st.subheader("Inspection Priority Filter")

    st.caption(
        "Focus the building ranking and data review lists "
        "on selected inspection priority categories."
    )

    if inventory.empty:

        st.info(
            "No buildings available for priority filtering."
        )

        return inventory.copy()

    if PRIORITY_FILTER_KEY not in st.session_state:

        st.session_state[PRIORITY_FILTER_KEY] = (
            list(PRIORITY_LEVELS)
        )

    with st.container(border=True):

        st.markdown("**Quick Filters**")

        col1, col2, col3 = st.columns(3)

        col1.button(
            "All Priorities",
            key="inspection_filter_all",
            width="stretch",
            on_click=apply_priority_preset,
            args=("All Priorities",),
            help="Show all selected portfolio buildings.",
        )

        col2.button(
            "Priority Inspection",
            key="inspection_filter_priority",
            width="stretch",
            on_click=apply_priority_preset,
            args=("Priority Inspection",),
            help="Show Critical and High priority buildings.",
        )

        col3.button(
            "Data Review",
            key="inspection_filter_review",
            width="stretch",
            on_click=apply_priority_preset,
            args=("Data Review",),
            help=(
                "Show Insufficient Data and Not Evaluated "
                "buildings without valid composite risk scores."
            ),
        )

        selected_priorities = st.multiselect(
            "Inspection Priority Categories",
            options=list(PRIORITY_LEVELS),
            key=PRIORITY_FILTER_KEY,
            placeholder="Select inspection priorities",
            help=(
                "Select one or more categories. "
                "Clear all categories to show no buildings."
            ),
        )

        selected_priorities = normalize_selected_priorities(
            selected_priorities
        )

        summary = calculate_priority_filter_summary(
            inventory,
            selected_priorities
        )

        filtered_inventory = filter_inventory_by_priority(
            inventory,
            selected_priorities
        )

        st.divider()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Portfolio Buildings",
            f"{summary['portfolio_buildings']:,}",
            help=(
                "Buildings selected by the main dashboard "
                "site, building type and building filters."
            ),
        )

        col2.metric(
            "Matching Buildings",
            f"{summary['matching_buildings']:,}",
            help=(
                "Buildings matching the local inspection "
                "priority filter."
            ),
        )

        col3.metric(
            "Matching Portfolio Share",
            f"{summary['matching_share_pct']:.2f}%",
            help=(
                "Matching buildings divided by the "
                "selected portfolio building count."
            ),
        )

        st.progress(
            summary["matching_share_pct"] / 100
        )

        st.caption(
            f"Matching scored buildings: "
            f"{summary['matching_scored_buildings']:,} | "
            f"Matching unscored buildings: "
            f"{summary['matching_unscored_buildings']:,}"
        )

        if summary["matching_buildings"] == 0:

            st.info(
                "No buildings match the selected "
                "priority categories."
            )

        elif summary["filter_active"]:

            st.caption(
                f"{summary['excluded_buildings']:,} buildings "
                "are excluded from the filtered building lists."
            )

        else:

            st.caption(
                "All inspection priority categories are selected."
            )

    st.caption(
        "This local filter affects building lists only. "
        "Portfolio KPIs, risk distribution charts, global "
        "risk ranks and classification thresholds remain "
        "unchanged."
    )

    return filtered_inventory
