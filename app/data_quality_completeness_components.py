"""Electricity data completeness analytics."""

import pandas as pd
import plotly.express as px
import streamlit as st


def prepare_completeness_analytics(data):
    """Prepare historical quality distributions and comparisons."""

    distribution = (
        data["eda_data_quality_category"]
        .fillna("Unavailable")
        .value_counts()
        .rename_axis("quality_category")
        .reset_index(name="building_count")
    )

    site_summary = (
        data.groupby("site_id", as_index=False)
        .agg(
            building_count=("building_id", "size"),
            available_buildings=(
                "electricity_completeness_pct", "count"
            ),
            mean_completeness_pct=(
                "electricity_completeness_pct", "mean"
            ),
            minimum_completeness_pct=(
                "electricity_completeness_pct", "min"
            ),
        )
        .sort_values(
            "mean_completeness_pct",
            ascending=True,
            na_position="last",
        )
        .reset_index(drop=True)
    )

    building_records = data[
        [
            "building_id",
            "site_id",
            "primaryspaceusage",
            "electricity_completeness_pct",
            "eda_data_quality_category",
        ]
    ].sort_values(
        ["electricity_completeness_pct", "building_id"],
        ascending=[True, True],
        na_position="last",
    ).reset_index(drop=True)

    return {
        "distribution": distribution,
        "site_summary": site_summary,
        "building_records": building_records,
    }


def render_electricity_completeness(data):
    """Render historical electricity completeness analytics."""

    st.subheader("Electricity Data Completeness")

    st.caption(
        "Historical electricity data availability "
        "across the selected buildings."
    )

    results = prepare_completeness_analytics(data)

    if data.empty:
        st.info("No buildings available for completeness analysis.")
        return results

    distribution = results["distribution"]
    site_summary = results["site_summary"]
    records = results["building_records"]

    tab1, tab2, tab3 = st.tabs([
        "Quality Distribution",
        "Site Comparison",
        "Building Records",
    ])

    with tab1:

        fig = px.pie(
            distribution,
            names="quality_category",
            values="building_count",
            hole=0.55,
            color="quality_category",
            color_discrete_map={
                "Critical": "#EF4444",
                "Unavailable": "#94A3B8",
            },
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent",
        )

        fig.update_layout(
            height=380,
            margin=dict(l=20, r=20, t=20, b=20),
            legend_title_text="Data Quality",
        )

        st.plotly_chart(
            fig,
            width="stretch",
            key="quality_category_distribution",
        )

        st.dataframe(
            distribution,
            hide_index=True,
            width="stretch",
        )

    with tab2:

        available_sites = site_summary.dropna(
            subset=["mean_completeness_pct"]
        )

        if available_sites.empty:

            st.info("No site completeness values available.")

        else:

            fig = px.bar(
                available_sites,
                x="mean_completeness_pct",
                y="site_id",
                orientation="h",
                color_discrete_sequence=["#38D9A9"],
                hover_data=[
                    "building_count",
                    "available_buildings",
                    "minimum_completeness_pct",
                ],
                labels={
                    "site_id": "Site",
                    "mean_completeness_pct":
                        "Mean Electricity Completeness (%)",
                },
            )

            fig.update_xaxes(range=[0, 100])

            fig.update_layout(
                height=max(300, len(available_sites) * 30 + 80),
                margin=dict(l=20, r=20, t=20, b=20),
            )

            st.plotly_chart(
                fig,
                width="stretch",
                key="quality_site_completeness",
            )

        st.dataframe(
            site_summary,
            hide_index=True,
            width="stretch",
        )

        st.caption(
            "Site averages are arithmetic means of available "
            "building-level completeness percentages."
        )

    with tab3:

        st.caption(
            "Buildings are ordered from lowest to highest "
            "electricity completeness. Missing values remain unavailable."
        )

        st.dataframe(
            records,
            hide_index=True,
            width="stretch",
            column_config={
                "building_id": "Building",
                "site_id": "Site",
                "primaryspaceusage": "Building Type",
                "electricity_completeness_pct":
                    st.column_config.NumberColumn(
                        "Electricity Completeness (%)",
                        format="%.2f",
                    ),
                "eda_data_quality_category": "Data Quality",
            },
        )

    return results
