"""Streamlit components for building-level energy intelligence."""

import numpy as np
import pandas as pd
import streamlit as st

from app.building_detail_service import (
    get_building_detail,
)

from app.risk_service import (
    PRIORITY_COLORS,
)


# ============================================================
# BUILDING DETAIL VALUE FORMATTING
# ============================================================

def format_building_value(
    value,
    decimals=2,
    suffix="",
):
    """Format numeric values while preserving missing data."""

    if value is None or pd.isna(value):
        return "N/A"

    numeric_value = float(value)

    if not np.isfinite(numeric_value):
        return "N/A"

    return f"{numeric_value:,.{decimals}f}{suffix}"


def format_building_text(value):
    """Format text values without replacing missing data."""

    if value is None or pd.isna(value):
        return "N/A"

    text = str(value).strip()

    return text if text else "N/A"


def format_building_boolean(value):
    """Distinguish positive, negative and unavailable states."""

    if value is None or pd.isna(value):
        return "N/A"

    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(
            "Expected a boolean assessment value."
        )

    return "Yes" if value else "No"


def get_building_priority_color(priority):
    """Return the existing inspection priority color."""

    return PRIORITY_COLORS.get(
        priority,
        "#94A3B8",
    )


# ============================================================
# BUILDING SELECTION COMPONENT
# ============================================================

import hashlib
import json

from app.building_detail_service import (
    validate_building_detail_source,
)


def get_building_selection_options(inventory):
    """Return building identifiers ordered by inspection risk."""

    validate_building_detail_source(
        inventory,
        ("building_id", "composite_risk_score"),
        "Building selection inventory",
    )

    ordered = inventory.sort_values(
        ["composite_risk_score", "building_id"],
        ascending=[False, True],
        na_position="last",
    )

    return ordered["building_id"].tolist()


def render_building_selector(inventory):
    """Render a filter-aware building selection widget."""

    building_ids = get_building_selection_options(
        inventory
    )

    if not building_ids:

        st.info(
            "No buildings match the selected filters."
        )

        return None

    selection_state_key = (
        "building_detail_selected_id"
    )

    scope_hash = hashlib.sha256(
        json.dumps(
            building_ids,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()[:24]

    selector_key = (
        f"building_detail_selector_{scope_hash}"
    )

    previous_selection = st.session_state.get(
        selection_state_key
    )

    default_building = (
        previous_selection
        if previous_selection in building_ids
        else building_ids[0]
    )

    active_scope_key = "building_detail_active_scope"

    if (
        selector_key not in st.session_state
        or st.session_state.get(active_scope_key)
        != scope_hash
    ):
        st.session_state[selector_key] = default_building

    st.session_state[active_scope_key] = scope_hash

    selected_building = st.selectbox(
        "Select Building",
        options=building_ids,
        key=selector_key,
        help=(
            "Select a building within the current "
            "portfolio filters to review its energy "
            "performance and engineering assessment."
        ),
    )

    st.session_state[selection_state_key] = (
        selected_building
    )

    st.caption(
        f"{len(building_ids):,} buildings available "
        "within the selected portfolio."
    )

    return selected_building



# ============================================================
# BUILDING PROFILE COMPONENT
# ============================================================

def render_building_profile(detail):
    """Render building identity and physical characteristics."""

    profile = detail["profile"]

    building_id = format_building_text(
        profile["building_id"]
    )

    site = format_building_text(
        profile["site_id"]
    )

    usage = format_building_text(
        profile["primaryspaceusage"]
    )

    floor_area = format_building_value(
        profile["floor_area_sqm"],
        decimals=2,
        suffix=" m²",
    )

    st.subheader("Building Profile")

    with st.container(border=True):

        st.markdown(f"### {building_id}")

        st.caption(
            f"{site} · {usage} · {floor_area}"
        )

        col1, col2, col3 = st.columns([1, 2.5, 1.2])

        with col1:
            st.metric("Site", site)

        with col2:
            st.metric("Building Type", usage)

        with col3:
            st.metric("Floor Area", floor_area)

        st.divider()

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Assessment Status",
                format_building_text(
                    profile["risk_assessment_status"]
                ),
            )

        with col2:
            st.metric(
                "Historical Data Quality",
                format_building_text(
                    profile["eda_data_quality_category"]
                ),
            )

        with col3:
            st.metric(
                "Test Evaluation",
                format_building_text(
                    profile["evaluation_status"]
                ),
            )

    st.caption(
        "Building characteristics and assessment metadata "
        "are based on the historical dataset."
    )

    return profile



# ============================================================
# PRIMARY BUILDING KPI CARDS
# ============================================================

def render_building_kpis(detail):
    """Render the primary historical building performance KPIs."""

    kpis = detail["kpis"]

    assessment = detail["assessment"]

    st.subheader("Building Performance Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Composite Risk Score",
            format_building_value(
                kpis["composite_risk_score"],
                decimals=2,
            ),
            help=(
                "Historical composite inspection risk score "
                "on a scale from 0 to 100. "
                "This is not a probability of equipment failure."
            ),
            border=True,
        )

    with col2:

        priority_value = str(
            kpis.get("inspection_priority", "")
        ).strip().lower()

        priority_color = {
            "critical": "#FF5C65",
            "high": "#F97316",
            "moderate": "#EAB308",
            "low": "#34D399",
            "insufficient data": "#94A3B8",
            "not evaluated": "#94A3B8"
        }.get(priority_value, "#94A3B8")

        st.html(
            "<style>"
            ".st-key-building_overview_priority_color "
            "[data-testid='stMetricValue'], "
            ".st-key-building_overview_priority_color "
            "[data-testid='stMetricValue'] * "
            f"{{ color: {priority_color} !important; }}"
            "</style>"
        )

        with st.container(key="building_overview_priority_color"):
            st.metric(
                "Inspection Priority",
                format_building_text(
                    kpis["inspection_priority"]
                ),
                help=(
                    "Engineering inspection priority derived "
                    "from the historical risk assessment."
                ),
                border=True,
            )

    with col3:

        st.metric(
            "Annual EUI",
            format_building_value(
                kpis["adjusted_annual_eui"],
                decimals=2,
            ),
            help=(
                "Adjusted annual electricity use intensity "
                "in kWh per square meter per year."
            ),
            border=True,
        )

        st.caption("kWh/m²/year")

    with col4:

        st.metric(
            "Anomaly Rate",
            format_building_value(
                kpis["anomaly_rate_pct"],
                decimals=2,
                suffix="%",
            ),
            help=(
                "Percentage of evaluated hourly observations "
                "classified as High or Critical anomalies "
                "during the historical test period."
            ),
            border=True,
        )

    st.caption(
        "Historical indicators are independent "
        "of the selected date range."
    )

    if not assessment["risk_score_available"]:

        st.info(
            "A composite risk score is unavailable. "
            "An unavailable score does not indicate low risk. "
            "Data quality review is required."
        )

    elif assessment["risk_assessment_status"] == (
        "Partial Assessment"
    ):

        st.warning(
            "This building has a partial risk assessment. "
            "Review missing indicators before confirming "
            "engineering inspection actions."
        )

    return kpis



# ============================================================
# DATA QUALITY AND ASSESSMENT INDICATORS
# ============================================================

def render_building_coverage(label, value):
    """Render a coverage indicator without imputing missing values."""

    if value is None or pd.isna(value):

        st.markdown(f"**{label}:** N/A")

        return None

    numeric_value = float(value)

    if (
        not np.isfinite(numeric_value)
        or not 0 <= numeric_value <= 100
    ):

        raise ValueError(
            f"Invalid coverage percentage: {label}"
        )

    st.progress(
        numeric_value / 100,
        text=(
            f"{label}: "
            f"{format_building_value(numeric_value, suffix='%')}"
        ),
    )

    return numeric_value


def render_building_data_quality(detail):
    """Render historical data quality and assessment confidence."""

    assessment = detail["assessment"]
    energy = detail["energy"]

    st.subheader(
        "Data Quality & Assessment Confidence"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Assessment Status",
            format_building_text(
                assessment["risk_assessment_status"]
            ),
            border=True,
        )

        available = assessment[
            "available_risk_indicator_count"
        ]

        total = assessment["total_risk_indicators"]

        indicator_count = (
            f"{available:.0f} / {total:.0f}"
            if available is not None
            else "N/A"
        )

        st.metric(
            "Available Risk Indicators",
            indicator_count,
            border=True,
        )

    with col2:

        st.metric(
            "Calibration Confidence",
            format_building_text(
                assessment["calibration_confidence"]
            ),
            border=True,
        )

        st.metric(
            "Historical Data Quality",
            format_building_text(
                assessment["eda_data_quality_category"]
            ),
            border=True,
        )

    coverage = {
        "Electricity Data Completeness":
            assessment["eda_electricity_completeness_pct"],

        "Test Data Coverage":
            assessment["test_coverage_pct"],

        "Risk Indicator Coverage":
            assessment["risk_indicator_coverage_pct"],

        "Normalized Indicator Coverage":
            assessment["normalized_indicator_coverage_pct"],

        "Energy Indicator Coverage":
            energy["energy_indicator_coverage_pct"],
    }

    with st.container(border=True):

        st.markdown("#### Indicator Coverage")

        for label, value in coverage.items():

            render_building_coverage(
                label,
                value,
            )

    with st.expander(
        "Detailed Assessment Information",
        expanded=False,
    ):

        st.markdown(
            "**Test Evaluation Available:** "
            + format_building_boolean(
                assessment["test_evaluation_available"]
            )
        )

        st.markdown(
            "**Risk Scoring Eligible:** "
            + format_building_boolean(
                assessment["risk_scoring_eligible"]
            )
        )

        st.markdown(
            "**Composite Scoring Ready:** "
            + format_building_boolean(
                assessment["composite_scoring_ready"]
            )
        )

        st.markdown(
            "**Critical Threshold Low Support:** "
            + format_building_boolean(
                assessment["critical_threshold_low_support"]
            )
        )

        st.markdown(
            "**Data Review Required:** "
            + format_building_boolean(
                assessment["data_review_required"]
            )
        )

        st.markdown(
            "**Confidence Review Required:** "
            + format_building_boolean(
                assessment["confidence_review_required"]
            )
        )

        st.markdown(
            "**Missing Risk Indicator Count:** "
            + format_building_value(
                assessment["missing_risk_indicator_count"],
                decimals=0,
            )
        )

        if assessment["missing_risk_indicator_count"] > 0:

            st.markdown(
                "**Missing Risk Indicators:** "
                + format_building_text(
                    assessment["missing_risk_indicators"]
                )
            )

    limitation = assessment["assessment_limitation"]

    if limitation not in (
        None,
        "",
        "No additional flagged limitation",
    ):

        st.warning(
            f"Assessment Limitation: {limitation}"
        )

    if assessment["data_review_required"] is True:

        st.info(
            "Data quality review is required before "
            "confirming the building risk assessment."
        )

    if assessment["confidence_review_required"] is True:

        st.caption(
            "Engineering verification is required before "
            "confirming inspection actions."
        )

    st.caption(
        "Data completeness and assessment confidence "
        "represent different aspects of analytical reliability. "
        "High data coverage does not guarantee "
        "a confirmed equipment fault."
    )

    return {
        "assessment": assessment,
        "coverage": coverage,
    }



# ============================================================
# INTEGRATED BUILDING DETAIL OVERVIEW
# ============================================================

def render_building_detail_styles():
    """Improve metric readability on the building details page."""

    st.markdown(
        """
        <style>
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] * {
            white-space: normal !important;
            overflow: hidden !important;
            text-overflow: clip !important;
            overflow-wrap: anywhere !important;
            word-break: normal !important;
            max-width: 100% !important;
            min-width: 0 !important;
            line-height: 1.25;
        }

        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] p {
            white-space: normal !important;
            overflow-wrap: anywhere;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_building_detail_overview(inventory):
    """Render the selected building overview and return its detail."""

    render_building_detail_styles()

    selected_building = render_building_selector(
        inventory
    )

    if selected_building is None:
        return None

    detail = get_building_detail(
        inventory,
        selected_building,
    )

    st.divider()

    render_building_kpis(detail)

    render_building_profile(detail)

    render_building_data_quality(detail)

    return detail
