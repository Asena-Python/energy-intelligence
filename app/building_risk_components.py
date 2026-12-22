"""Building-level historical risk assessment components."""

import streamlit as st

from app.building_detail_components import (
    format_building_value,
    format_building_text,
    get_building_priority_color,
)


def render_building_risk_assessment(detail):
    """Render the selected building's historical risk assessment."""

    building_id = detail["building_id"]
    assessment = detail["assessment"]

    st.header("Building Risk Assessment")

    st.caption(
        f"{building_id} | Historical inspection risk assessment"
    )

    score = assessment["composite_risk_score"]

    score_available = assessment["risk_score_available"]

    priority = assessment["inspection_priority"]

    status = assessment["risk_assessment_status"]

    # ========================================================
    # RISK OVERVIEW
    # ========================================================

    st.subheader("Risk Assessment Overview")

    col1, col2, col3, col4 = st.columns(
        [1, 1, 1.8, 1]
    )

    col1.metric(
        "Composite Risk Score",
        format_building_value(score, 2),
    )

    with col2:
        with st.container(key="detail_risk_priority"):
            st.metric(
                "Inspection Priority",
                format_building_text(priority),
            )

    priority_color = get_building_priority_color(priority)

    st.markdown(
        f"""
        <style>
        .st-key-detail_risk_priority
        [data-testid="stMetricValue"] {{
            color: {priority_color} !important;
        }}
        .st-key-detail_risk_progress
        [role="progressbar"] > div {{
            background-color: #334155 !important;
        }}

        .st-key-detail_risk_progress
        [role="progressbar"] > div > div {{
            background-color: {priority_color} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    col3.metric(
        "Assessment Status",
        format_building_text(status),
    )

    col4.metric(
        "Risk Percentile",
        format_building_value(
            assessment["risk_percentile"],
            2,
            "%",
        ),
    )

    if score_available:

        with st.container(key="detail_risk_progress"):
            st.progress(
                float(score) / 100,
                text="Composite inspection risk score (0-100)",
            )

        if priority == "Critical":

            st.error(
                "Critical inspection priority. "
                "Prioritize engineering verification."
            )

        elif priority == "High":

            st.warning(
                "High inspection priority. "
                "Schedule a targeted technical review."
            )

        elif priority == "Moderate":

            st.info(
                "Moderate inspection priority. "
                "Review identified risk indicators."
            )

        else:

            st.success(
                "Low relative inspection priority. "
                "Continue routine monitoring."
            )

    else:

        st.warning(
            "A composite risk score is unavailable. "
            "Review data availability and assessment eligibility "
            "before assigning inspection priority."
        )

    # ========================================================
    # STRUCTURAL AND OPERATIONAL RISK
    # ========================================================

    st.divider()

    st.subheader("Risk Score Composition")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Structural Energy Performance**")

        st.metric(
            "Structural Risk Score",
            format_building_value(
                assessment["structural_risk_score"],
                2,
            ),
        )

        st.metric(
            "Structural Risk Contribution",
            format_building_value(
                assessment["structural_risk_contribution"],
                2,
                " pts",
            ),
        )

        st.metric(
            "Structural Risk Share",
            format_building_value(
                assessment["structural_risk_share_pct"],
                2,
                "%",
            ),
        )

        st.caption(
            "Energy intensity, base load and demand performance."
        )

    with col2:

        st.markdown("**Operational Anomaly Risk**")

        st.metric(
            "Operational Risk Score",
            format_building_value(
                assessment["operational_risk_score"],
                2,
            ),
        )

        st.metric(
            "Operational Risk Contribution",
            format_building_value(
                assessment["operational_risk_contribution"],
                2,
                " pts",
            ),
        )

        st.metric(
            "Operational Risk Share",
            format_building_value(
                assessment["operational_risk_share_pct"],
                2,
                "%",
            ),
        )

        st.caption(
            "Anomaly frequency, severity, persistence "
            "and relative energy deviation."
        )

    st.caption(
        "Risk contributions represent weighted components "
        "of the composite inspection risk score."
    )

    # ========================================================
    # RELATIVE RISK RANKING
    # ========================================================

    st.divider()

    st.subheader("Relative Risk Ranking")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Global Risk Rank",
        format_building_value(
            assessment["global_risk_rank"],
            0,
        ),
    )

    col2.metric(
        "Site Risk Rank",
        format_building_value(
            assessment["site_risk_rank"],
            0,
        ),
    )

    col3.metric(
        "Building Type Risk Rank",
        format_building_value(
            assessment["usage_risk_rank"],
            0,
        ),
    )

    st.caption(
        "Rank 1 represents the highest historical inspection "
        "risk within the corresponding reference group."
    )

    # ========================================================
    # ASSESSMENT CONFIDENCE
    # ========================================================

    st.divider()

    st.subheader("Assessment Confidence")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Risk Indicator Coverage",
        format_building_value(
            assessment["risk_indicator_coverage_pct"],
            2,
            "%",
        ),
    )

    col2.metric(
        "Available Risk Weight",
        format_building_value(
            assessment["available_risk_weight_pct"],
            2,
            "%",
        ),
    )

    col3.metric(
        "Calibration Confidence",
        format_building_text(
            assessment["calibration_confidence"],
        ),
    )

    limitation = assessment["assessment_limitation"]

    if limitation is not None and str(limitation).strip():

        st.caption(
            f"Assessment limitation: {limitation}"
        )

    if assessment["confidence_review_required"]:

        st.warning(
            "Review assessment confidence before confirming "
            "engineering actions."
        )

    if assessment["data_review_required"]:

        st.info(
            "Data quality or availability requires further review."
        )

    st.caption(
        "Historical risk scores are independent of the "
        "selected operational date range."
    )

    st.caption(
        "Risk scores support inspection prioritization. "
        "They do not represent failure probabilities "
        "or confirmed equipment faults."
    )

    return {
        "building_id": building_id,
        "composite_risk_score": score,
        "risk_score_available": score_available,
        "inspection_priority": priority,
        "risk_assessment_status": status,
        "structural_risk_score": (
            assessment["structural_risk_score"]
        ),
        "operational_risk_score": (
            assessment["operational_risk_score"]
        ),
        "structural_risk_contribution": (
            assessment["structural_risk_contribution"]
        ),
        "operational_risk_contribution": (
            assessment["operational_risk_contribution"]
        ),
        "global_risk_rank": assessment["global_risk_rank"],
        "site_risk_rank": assessment["site_risk_rank"],
        "usage_risk_rank": assessment["usage_risk_rank"],
        "assessment_scope": "Historical Risk Assessment",
    }
