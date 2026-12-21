"""
Energy Intelligence
Main Streamlit Application
"""

from pathlib import Path
from datetime import date
import sys

import streamlit as st


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# APPLICATION IMPORTS
# ============================================================

from app.data_loader import load_building_inventory

from app.views import (
    overview,
    forecasting,
    anomalies,
    inspection,
    building_details,
    data_quality
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Energy Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# NAVIGATION CONFIGURATION
# ============================================================

PAGES = {
    "Executive Overview": overview.render,
    "Energy Forecasting": forecasting.render,
    "Anomaly Detection": anomalies.render,
    "Inspection Priority": inspection.render,
    "Building Details": building_details.render,
    "Data Quality": data_quality.render
}


# ============================================================
# ANALYSIS PERIOD
# ============================================================

TEST_START_DATE = date(2017, 10, 1)
TEST_END_DATE = date(2017, 12, 31)


# ============================================================
# LOAD BUILDING INVENTORY
# ============================================================

try:
    inventory = load_building_inventory()

except Exception as error:
    st.error(f"Building inventory could not be loaded: {error}")
    st.stop()


# ============================================================
# FILTER RESET
# ============================================================

def reset_filters():

    st.session_state["site_filter"] = "All Sites"

    st.session_state["usage_filter"] = "All Building Types"

    st.session_state["building_filter"] = "All Buildings"

    st.session_state["date_filter"] = (
        TEST_START_DATE,
        TEST_END_DATE
    )


def reset_dependent_filters():

    st.session_state["usage_filter"] = "All Building Types"

    st.session_state["building_filter"] = "All Buildings"


def reset_building_filter():

    st.session_state["building_filter"] = "All Buildings"


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("⚡ Energy Intelligence")

    st.caption("Building Energy Management")

    st.divider()

    st.subheader("Navigation")

    selected_page = st.radio(
        "Select Page",
        options=list(PAGES.keys()),
        label_visibility="collapsed",
        key="main_navigation"
    )

    st.divider()

    st.subheader("Filters")

    # --------------------------------------------------------
    # SITE FILTER
    # --------------------------------------------------------

    site_options = ["All Sites"] + sorted(
        inventory["site_id"].dropna().unique().tolist()
    )

    selected_site = st.selectbox(
        "Site",
        options=site_options,
        key="site_filter",
        on_change=reset_dependent_filters
    )

    filtered_inventory = inventory.copy()

    if selected_site != "All Sites":

        filtered_inventory = filtered_inventory[
            filtered_inventory["site_id"] == selected_site
        ]

    # --------------------------------------------------------
    # BUILDING TYPE FILTER
    # --------------------------------------------------------

    usage_options = ["All Building Types"] + sorted(
        filtered_inventory[
            "primaryspaceusage"
        ].dropna().unique().tolist()
    )

    selected_usage = st.selectbox(
        "Building Type",
        options=usage_options,
        key="usage_filter",
        on_change=reset_building_filter
    )

    if selected_usage != "All Building Types":

        filtered_inventory = filtered_inventory[
            filtered_inventory["primaryspaceusage"]
            == selected_usage
        ]

    # --------------------------------------------------------
    # BUILDING FILTER
    # --------------------------------------------------------

    building_options = ["All Buildings"] + sorted(
        filtered_inventory[
            "building_id"
        ].dropna().unique().tolist()
    )

    selected_building = st.selectbox(
        "Building",
        options=building_options,
        key="building_filter"
    )

    if selected_building != "All Buildings":

        filtered_inventory = filtered_inventory[
            filtered_inventory["building_id"]
            == selected_building
        ]

    # --------------------------------------------------------
    # DATE FILTER
    # --------------------------------------------------------

    selected_dates = st.date_input(
        "Analysis Period",
        value=(TEST_START_DATE, TEST_END_DATE),
        min_value=TEST_START_DATE,
        max_value=TEST_END_DATE,
        format="DD/MM/YYYY",
        key="date_filter"
    )

    st.caption("Historical Test Period")

    # --------------------------------------------------------
    # RESET FILTERS
    # --------------------------------------------------------

    st.button(
        "Reset Filters",
        on_click=reset_filters,
        use_container_width=True
    )

    st.divider()

    st.caption(
        f"Selected Buildings: {len(filtered_inventory):,}"
    )

    st.caption("Version 1.0.0")


# ============================================================
# DATE RANGE VALIDATION
# ============================================================

if len(selected_dates) != 2:

    st.warning("Please select both start and end dates.")

    st.stop()


# ============================================================
# SHARED FILTER CONTEXT
# ============================================================

st.session_state["filter_context"] = {
    "site": selected_site,
    "building_type": selected_usage,
    "building": selected_building,
    "start_date": selected_dates[0],
    "end_date": selected_dates[1],
    "building_ids": filtered_inventory[
        "building_id"
    ].tolist()
}


# ============================================================
# RENDER SELECTED PAGE
# ============================================================

PAGES[selected_page]()


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Energy Intelligence | Version 1.0.0 | "
    "Building Data Genome Project 2"
)