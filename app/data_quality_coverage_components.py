"""Model evaluation and risk assessment coverage analytics."""

import pandas as pd
import plotly.express as px
import streamlit as st

from app.data_quality_service import (
    calculate_data_quality_kpis,
)


STATUS_COLORS = {
    "Complete Assessment": "#22C55E",
    "Partial Assessment": "#EAB308",
    "Insufficient Data": "#F97316",
    "Not Evaluated": "#94A3B8",
    "Unavailable": "#64748B",
}


def prepare_coverage_analytics(data):
    """Prepare coverage and assessment reliability summaries."""

    kpis = calculate_data_quality_kpis(data)

    coverage = pd.DataFrame([
        {
            "assessment": "Model Evaluation",
            "available": kpis["evaluated_buildings"],
            "unavailable": kpis["not_evaluated_buildings"],
            "coverage_pct": kpis["evaluation_coverage_pct"],
        },
        {
            "assessment": "Risk Assessment",
            "available": kpis["risk_scored_buildings"],
            "unavailable": kpis["risk_unscored_buildings"],
            "coverage_pct": kpis["risk_assessment_coverage_pct"],
        },
    ])

    status_distribution = (
        data["risk_assessment_status"]
        .fillna("Unavailable")
        .value_counts()
        .rename_axis("assessment_status")
        .reset_index(name="building_count")
    )

    reliability_records = data[
        [
            "building_id",
            "site_id",
            "test_evaluation_available",
            "test_coverage_pct",
            "risk_assessment_status",
            "risk_indicator_coverage_pct",
            "calibration_confidence",
            "critical_threshold_low_support",
            "data_review_required",
            "confidence_review_required",
            "assessment_limitation",
        ]
    ].copy()

    reliability_records = reliability_records.sort_values(
        [
            "data_review_required",
            "confidence_review_required",
            "test_coverage_pct",
            "building_id",
        ],
        ascending=[False, False, True, True],
        na_position="last",
    ).reset_index(drop=True)

    return {
        "coverage": coverage,
        "status_distribution": status_distribution,
        "reliability_records": reliability_records,
    }


def render_assessment_coverage(data):
    """Render model coverage and risk assessment reliability."""

    st.subheader("Model & Risk Assessment Coverage")

    st.caption(
        "Historical test evaluation and risk scoring "
        "availability across selected buildings."
    )

    results = prepare_coverage_analytics(data)

    if data.empty:
        st.info("No buildings available for coverage analysis.")
        return results

    tab1, tab2, tab3 = st.tabs([
        "Evaluation Coverage",
        "Assessment Status",
        "Assessment Reliability",
    ])

    with tab1:

        for row in results["coverage"].itertuples(index=False):

            st.markdown(f"**{row.assessment} Coverage**")

            st.progress(
                float(row.coverage_pct) / 100,
                text=(
                    f"{row.coverage_pct:.2f}% | "
                    f"{row.available:,} / {len(data):,} buildings"
                ),
            )

        st.dataframe(
            results["coverage"],
            hide_index=True,
            width="stretch",
            column_config={
                "assessment": "Assessment",
                "available": "Available Buildings",
                "unavailable": "Unavailable Buildings",
                "coverage_pct": st.column_config.NumberColumn(
                    "Coverage (%)",
                    format="%.2f",
                ),
            },
        )

        st.caption(
            "Model evaluation availability does not guarantee "
            "sufficient indicators for composite risk scoring."
        )

    with tab2:

        distribution = results["status_distribution"]

        fig = px.bar(
            distribution,
            x="building_count",
            y="assessment_status",
            orientation="h",
            color="assessment_status",
            color_discrete_map=STATUS_COLORS,
            text="building_count",
            labels={
                "building_count": "Buildings",
                "assessment_status": "Assessment Status",
            },
        )

        fig.update_traces(
            textposition="outside",
            cliponaxis=False,
        )

        fig.update_layout(
            height=350,
            showlegend=False,
            margin=dict(l=20, r=50, t=20, b=20),
        )

        st.plotly_chart(
            fig,
            width="stretch",
            key="quality_assessment_status",
        )

        st.dataframe(
            distribution,
            hide_index=True,
            width="stretch",
        )

    with tab3:

        st.caption(
            "Buildings requiring data or confidence review "
            "are displayed first."
        )

        st.dataframe(
            results["reliability_records"],
            hide_index=True,
            width="stretch",
            column_config={
                "building_id": "Building",
                "site_id": "Site",
                "test_evaluation_available":
                    "Evaluation Available",
                "test_coverage_pct":
                    st.column_config.NumberColumn(
                        "Test Coverage (%)",
                        format="%.2f",
                    ),
                "risk_assessment_status":
                    "Assessment Status",
                "risk_indicator_coverage_pct":
                    st.column_config.NumberColumn(
                        "Risk Indicator Coverage (%)",
                        format="%.2f",
                    ),
                "calibration_confidence":
                    "Calibration Confidence",
                "critical_threshold_low_support":
                    "Limited Critical Threshold Support",
                "data_review_required":
                    "Data Review Required",
                "confidence_review_required":
                    "Confidence Review Required",
                "assessment_limitation":
                    "Assessment Limitation",
            },
        )

        st.info(
            "Missing risk scores must not be interpreted "
            "as zero risk or low inspection priority."
        )

    return results
