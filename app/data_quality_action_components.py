"""Data quality action plans and historical CSV exports."""

import streamlit as st

from app.risk_service import get_filtered_risk_inventory
from app.recommendation_service import get_data_quality_action_plan
from app.risk_export_service import (
    create_data_quality_action_plan_export,
)
from app.export_service import create_csv_export
from app.export_components import render_csv_download


def render_data_quality_actions(data, indicator_results):
    """Render historical quality actions and scoped downloads."""

    building_ids = data["building_id"].tolist()

    inventory = get_filtered_risk_inventory(
        building_ids=building_ids
    )

    if set(inventory["building_id"]) != set(building_ids):
        raise ValueError("Data quality action scope mismatch.")

    actions = get_data_quality_action_plan(inventory)

    if not actions.empty:

        if not set(actions["building_id"]).issubset(
            set(building_ids)
        ):
            raise ValueError("Action plan building scope mismatch.")

        if actions["building_id"].duplicated().any():
            raise ValueError("Duplicate action plan buildings.")

    indicator_records = indicator_results["records"]

    if set(indicator_records["building_id"]) != set(building_ids):
        raise ValueError("Energy indicator export scope mismatch.")

    st.subheader("Data Quality Action Plan")

    st.caption(
        "Historical engineering actions for buildings "
        "without an available composite risk score."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Buildings Requiring Action",
        f"{len(actions):,}",
    )

    col2.metric(
        "Insufficient Data",
        f"{data['risk_assessment_status'].eq('Insufficient Data').sum():,}",
    )

    col3.metric(
        "Not Evaluated",
        f"{data['risk_assessment_status'].eq('Not Evaluated').sum():,}",
    )

    if actions.empty:

        st.info(
            "No unscored building action plans "
            "for the selected filters."
        )

    else:

        st.dataframe(
            actions,
            hide_index=True,
            width="stretch",
            column_config={
                "building_id": "Building",
                "site_id": "Site",
                "primaryspaceusage": "Building Type",
                "inspection_priority": "Inspection Priority",
                "risk_assessment_status": "Assessment Status",
                "general_inspection_action": "General Action",
                "engineering_recommendations":
                    "Engineering Recommendations",
                "recommendation_count": "Recommended Actions",
                "assessment_limitation": "Assessment Limitation",
                "data_review_required": "Data Review Required",
            },
        )

    st.info(
        "Resolve missing meter data, coverage limitations "
        "and assessment reliability issues before "
        "confirming engineering inspection priorities."
    )

    with st.expander("Export Data Quality Reports"):

        st.caption(
            "Exports respect the selected building filters. "
            "Historical quality results are independent "
            "of the operational date range."
        )

        quality_payload = create_csv_export(
            data,
            export_name="data_quality_inventory_historical",
        )

        indicator_payload = create_csv_export(
            indicator_records,
            export_name="energy_indicator_review_historical",
        )

        action_payload = create_data_quality_action_plan_export(
            inventory
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            render_csv_download(
                payload=quality_payload,
                label="Download Data Quality Inventory CSV",
                key="download_quality_inventory",
            )

        with col2:

            render_csv_download(
                payload=indicator_payload,
                label="Download Energy Indicator Review CSV",
                key="download_quality_energy_indicators",
            )

        with col3:

            render_csv_download(
                payload=action_payload,
                label="Download Data Quality Action Plan CSV",
                key="download_quality_action_plan",
            )

    return {
        "actions": actions,
        "action_count": len(actions),
        "quality_export_rows": quality_payload["row_count"],
        "indicator_export_rows": indicator_payload["row_count"],
        "action_export_rows": action_payload["row_count"],
    }
