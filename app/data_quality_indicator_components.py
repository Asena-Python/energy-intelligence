"""Engineering review of unusual historical energy indicators."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


def prepare_energy_indicator_review(data):
    """Identify statistical review candidates without modifying data."""

    records = data[
        [
            "building_id",
            "site_id",
            "primaryspaceusage",
            "peak_power_kw",
            "load_factor_pct",
            "electricity_completeness_pct",
            "eda_data_quality_category",
        ]
    ].copy()

    peak = pd.to_numeric(
        records["peak_power_kw"],
        errors="raise",
    )

    valid_peak = peak[
        np.isfinite(peak) & peak.gt(0)
    ]

    median_peak = (
        float(valid_peak.median())
        if not valid_peak.empty else None
    )

    records["peak_to_selected_median_ratio"] = (
        peak / median_peak
        if median_peak is not None else np.nan
    )

    records["peak_available"] = np.isfinite(peak)

    records = records.sort_values(
        ["peak_power_kw", "building_id"],
        ascending=[False, True],
        na_position="last",
    ).reset_index(drop=True)

    positive_records = records.loc[
        records["peak_available"]
        & records["peak_power_kw"].gt(0)
    ].copy()

    top_records = positive_records.head(20).copy()

    return {
        "records": records,
        "positive_records": positive_records,
        "top_records": top_records,
        "median_peak_kw": median_peak,
        "maximum_peak_kw": (
            float(valid_peak.max())
            if not valid_peak.empty else None
        ),
        "available_peak_buildings": int(
            records["peak_available"].sum()
        ),
        "missing_peak_buildings": int(
            (~records["peak_available"]).sum()
        ),
    }


def render_energy_indicator_review(data):
    """Display recorded energy indicators for engineering review."""

    st.subheader("Suspicious Energy Indicators")

    st.caption(
        "Historical peak demand screening and "
        "engineering verification candidates."
    )

    results = prepare_energy_indicator_review(data)

    if data.empty:

        st.info("No buildings available for indicator review.")

        return results

    st.warning(
        "Unusually high recorded power values may reflect "
        "actual demand, meter scaling, unit inconsistencies "
        "or source data issues. These values require "
        "engineering verification and are not confirmed errors."
    )

    median = results["median_peak_kw"]
    maximum = results["maximum_peak_kw"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Peak Data Available",
        f"{results['available_peak_buildings']:,}",
    )

    col2.metric(
        "Peak Data Unavailable",
        f"{results['missing_peak_buildings']:,}",
    )

    col3.metric(
        "Median Positive Peak",
        f"{median:,.2f} kW"
        if median is not None else "N/A",
    )

    col4.metric(
        "Maximum Recorded Peak",
        f"{maximum:,.2f} kW"
        if maximum is not None else "N/A",
    )

    tab1, tab2, tab3 = st.tabs([
        "Peak Power Distribution",
        "Highest Recorded Peaks",
        "Engineering Verification Records",
    ])

    with tab1:

        positive = results["positive_records"]

        if positive.empty:

            st.info("No positive peak power values available.")

        else:

            fig = px.scatter(
                positive,
                x="electricity_completeness_pct",
                y="peak_power_kw",
                color="site_id",
                hover_name="building_id",
                hover_data=[
                    "primaryspaceusage",
                    "load_factor_pct",
                ],
                log_y=True,
                labels={
                    "electricity_completeness_pct":
                        "Electricity Completeness (%)",
                    "peak_power_kw":
                        "Recorded Peak Power (kW, log scale)",
                    "site_id": "Site",
                },
            )

            fig.update_layout(
                height=450,
                margin=dict(l=20, r=20, t=20, b=20),
            )

            st.plotly_chart(
                fig,
                width="stretch",
                key="quality_peak_distribution",
            )

        st.caption(
            "Only positive finite peak values are included "
            "in the logarithmic visualization."
        )

    with tab2:

        top = results["top_records"]

        if top.empty:

            st.info("No positive peak demand records available.")

        else:

            fig = px.bar(
                top.sort_values("peak_power_kw"),
                x="peak_power_kw",
                y="building_id",
                orientation="h",
                color_discrete_sequence=["#F97316"],
                hover_data=[
                    "site_id",
                    "primaryspaceusage",
                    "electricity_completeness_pct",
                ],
                labels={
                    "building_id": "Building",
                    "peak_power_kw": "Recorded Peak Power (kW)",
                },
            )

            fig.update_layout(
                height=max(300, len(top) * 30 + 80),
                margin=dict(l=20, r=20, t=20, b=20),
            )

            st.plotly_chart(
                fig,
                width="stretch",
                key="quality_highest_peak_records",
            )

        st.caption(
            "Up to 20 buildings with the highest positive "
            "recorded peak demand in the selected portfolio. "
            "Ranking alone does not establish a data error."
        )

    with tab3:

        st.dataframe(
            results["records"],
            hide_index=True,
            width="stretch",
            column_config={
                "building_id": "Building",
                "site_id": "Site",
                "primaryspaceusage": "Building Type",
                "peak_power_kw":
                    st.column_config.NumberColumn(
                        "Recorded Peak Power (kW)",
                        format="%.2f",
                    ),
                "load_factor_pct":
                    st.column_config.NumberColumn(
                        "Load Factor (%)",
                        format="%.2f",
                    ),
                "electricity_completeness_pct":
                    st.column_config.NumberColumn(
                        "Electricity Completeness (%)",
                        format="%.2f",
                    ),
                "eda_data_quality_category":
                    "Data Quality",
                "peak_to_selected_median_ratio":
                    st.column_config.NumberColumn(
                        "Peak / Selected Portfolio Median",
                        format="%.2f",
                    ),
                "peak_available": "Peak Data Available",
            },
        )

        st.markdown("**Recommended Engineering Verification**")

        st.markdown(
            "- Verify original meter units and scaling factors.\n"
            "- Confirm CT/PT ratios where applicable.\n"
            "- Compare recorded peaks with installed capacity.\n"
            "- Review meter timestamps and source records.\n"
            "- Confirm suspicious values before corrective action."
        )

        st.caption(
            "The median ratio is a descriptive comparison "
            "within the selected portfolio, not a physical "
            "equipment limit or an anomaly classification."
        )

    return results
