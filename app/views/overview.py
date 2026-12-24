"""
Energy Intelligence
Executive Overview Page
"""

import streamlit as st

from app.export_components import render_csv_download
from app.performance_export_service import (
    create_building_performance_export,
)

from app.data_loader import calculate_portfolio_kpis

from app.performance_components import (
    render_performance_comparisons
)


def render():

    # ========================================================
    # FILTER CONTEXT
    # ========================================================

    filters = st.session_state.get("filter_context", {})

    building_ids = filters.get("building_ids")

    kpis = calculate_portfolio_kpis(building_ids)


    # ========================================================
    # KPI FORMATTING
    # ========================================================

    risk_coverage = (
        f"{kpis['risk_coverage_pct']:.2f}%"
        if kpis["risk_coverage_pct"] is not None
        else "N/A"
    )

    anomaly_rate = (
        f"{kpis['anomaly_rate_pct']:.2f}%"
        if kpis["anomaly_rate_pct"] is not None
        else "N/A"
    )


    # ========================================================
    # PAGE HEADER
    # ========================================================

    st.title("Executive Overview")

    st.caption(
        "Building Energy Monitoring & Inspection Prioritization"
    )

    st.divider()


    # ========================================================
    # PORTFOLIO PERFORMANCE
    # ========================================================

    st.subheader("Portfolio Performance")

    st.caption(
        "Selected building portfolio | "
        "Full historical test period: Oct–Dec 2017"
    )

    kpi_1, kpi_2, kpi_3, kpi_4 = st.columns(4)

    with kpi_1:

        st.metric(
            "Total Buildings",
            f"{kpis['total_buildings']:,}",
            border=True,
            help="Number of buildings in the selected portfolio."
        )

        st.caption("Building Portfolio")

    with kpi_2:

        st.metric(
            "Total Sites",
            f"{kpis['total_sites']:,}",
            border=True,
            help="Number of sites represented by selected buildings."
        )

        st.caption("Monitoring Locations")

    with kpi_3:

        st.metric(
            "Risk-Scored Buildings",
            f"{kpis['risk_scored_buildings']:,}",
            border=True,
            help="Buildings with a valid composite risk score."
        )

        st.caption(f"{risk_coverage} Assessment Coverage")

    with kpi_4:

        st.metric(
            "Anomaly Rate",
            anomaly_rate,
            border=True,
            help=(
                "High and Critical anomaly candidates divided "
                "by evaluated hourly records."
            )
        )

        st.caption(
            f"{kpis['total_anomaly_records']:,} Anomaly Candidates"
        )

    st.caption(
        "Portfolio KPIs respond to site, building type and "
        "building filters. Date-specific calculations are "
        "not yet enabled."
    )

    st.divider()


    # ========================================================
    # BUILDING PERFORMANCE COMPARISONS
    # ========================================================

    _render_overview_panels()

    st.divider()

    render_performance_comparisons(
        building_ids=building_ids
    )

    with st.expander("Export Portfolio Building Performance"):

        st.caption(
            "Historical energy performance for the selected "
            "portfolio. Sidebar building filters are applied. "
            "Independent of the operational date range."
        )

        performance_payload = create_building_performance_export(
            building_ids=building_ids,
            site_id=filters.get("site"),
            building_id=filters.get("building"),
        )

        render_csv_download(
            payload=performance_payload,
            label="Download Portfolio Building Performance CSV",
            key="download_overview_portfolio_performance",
        )


    st.divider()


    # ========================================================
    # ENERGY PERFORMANCE
    # ========================================================



# ============================================================
# EXECUTIVE OVERVIEW VISUALIZATIONS
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from app.data_loader import load_building_inventory


_OVERVIEW_DATA = (
    Path(__file__).resolve().parents[2] / "data" / "processed"
)

_PRIORITY_COLORS = {
    "Critical": "#EF4444",
    "High": "#F97316",
    "Moderate": "#EAB308",
    "Low": "#34D399",
    "Insufficient Data": "#94A3B8",
    "Not Evaluated": "#64748B",
    "Unclassified": "#64748B"
}

_SEVERITY_COLORS = {
    "Normal": "#22C55E",
    "Warning": "#EAB308",
    "High": "#F97316",
    "Critical": "#EF4444"
}


@st.cache_data(show_spinner=False)
def _load_overview_risk(building_ids):

    columns = [
        "building_id",
        "inspection_priority",
        "composite_risk_score",
        "global_risk_rank"
    ]

    risk = pd.read_parquet(
        _OVERVIEW_DATA / "risk_final" / "building_risk_inventory.parquet",
        columns=columns
    )

    selected = pd.DataFrame({
        "building_id": list(building_ids)
    })

    return selected.merge(
        risk,
        on="building_id",
        how="left",
        validate="one_to_one"
    )


@st.cache_data(show_spinner=False)
def _load_overview_operations(site_groups, start_date, end_date):

    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date) + pd.Timedelta(days=1)

    daily_frames = []

    severity_counts = pd.Series(
        0,
        index=list(_SEVERITY_COLORS),
        dtype="int64"
    )

    for site, building_ids in site_groups:

        file = (
            _OVERVIEW_DATA
            / "anomaly_results"
            / f"{site}.parquet"
        )

        hourly = pd.read_parquet(
            file,
            columns=[
                "timestamp",
                "building_id",
                "actual_kwh",
                "predicted_kwh",
                "severity"
            ],
            filters=[
                ("building_id", "in", list(building_ids)),
                ("timestamp", ">=", start),
                ("timestamp", "<", end)
            ]
        )

        if hourly.empty:
            continue

        severity = (
            hourly["severity"]
            .astype("string")
            .str.strip()
            .str.title()
        )

        severity_counts += (
            severity.value_counts()
            .reindex(severity_counts.index, fill_value=0)
            .astype("int64")
        )

        valid = hourly[
            np.isfinite(hourly["actual_kwh"])
            & np.isfinite(hourly["predicted_kwh"])
        ].copy()

        if not valid.empty:

            valid["date"] = pd.to_datetime(
                valid["timestamp"]
            ).dt.normalize()

            daily_frames.append(
                valid.groupby("date")[
                    ["actual_kwh", "predicted_kwh"]
                ].sum()
            )

    if daily_frames:
        daily = (
            pd.concat(daily_frames)
            .groupby(level=0)
            .sum()
            .sort_index()
            .reindex(
                pd.date_range(
                    start,
                    end - pd.Timedelta(days=1),
                    freq="D"
                )
            )
        )
    else:
        daily = pd.DataFrame(
            columns=["actual_kwh", "predicted_kwh"]
        )

    return daily, severity_counts


def _render_overview_panels():

    filters = st.session_state.get("filter_context", {})

    building_ids = tuple(
        filters.get("building_ids", [])
    )

    inventory = load_building_inventory()

    selected = inventory[
        inventory["building_id"].isin(building_ids)
    ]

    site_groups = tuple(
        (str(site), tuple(group["building_id"]))
        for site, group in selected.groupby(
            "site_id", observed=True
        )
    )

    if not building_ids:
        st.info("No buildings match the selected filters.")
        return

    risk = _load_overview_risk(building_ids)

    with st.spinner("Loading portfolio energy analytics..."):

        daily, severity = _load_overview_operations(
            site_groups,
            filters["start_date"],
            filters["end_date"]
        )

    # ENERGY CONSUMPTION

    left, right = st.columns([2, 1])

    with left:

        with st.container(border=True):

            st.subheader("Energy Consumption")
            st.caption("Daily Actual vs. Predicted Consumption")

            if daily.empty:

                st.info("No valid consumption records available.")

            else:

                fig = go.Figure()

                fig.add_trace(go.Scatter(
                    x=daily.index,
                    y=daily["actual_kwh"],
                    name="Actual",
                    mode="lines",
                    line=dict(color="#34D399", width=2)
                ))

                fig.add_trace(go.Scatter(
                    x=daily.index,
                    y=daily["predicted_kwh"],
                    name="Predicted",
                    mode="lines",
                    line=dict(
                        color="#60A5FA",
                        width=2,
                        dash="dash"
                    )
                ))

                fig.update_layout(
                    height=340,
                    margin=dict(l=15, r=15, t=20, b=15),
                    yaxis_title="Electricity (kWh/day)",
                    hovermode="x unified",
                    legend=dict(orientation="h")
                )

                st.plotly_chart(
                    fig,
                    width="stretch",
                    key="overview_energy"
                )

                st.caption(
                    "Selected historical test period. "
                    "Only matched valid observations are included."
                )

    # RISK DISTRIBUTION

    with right:

        with st.container(border=True):

            st.subheader("Risk Distribution")
            st.caption("Building Inspection Priority")

            counts = (
                risk["inspection_priority"]
                .astype("string")
                .fillna("Unclassified")
                .value_counts()
            )

            fig = go.Figure(go.Pie(
                labels=counts.index,
                values=counts.values,
                hole=0.65,
                marker=dict(
                    colors=[
                        _PRIORITY_COLORS.get(
                            label, "#94A3B8"
                        )
                        for label in counts.index
                    ]
                ),
                textinfo="percent"
            ))

            fig.update_layout(
                height=340,
                margin=dict(l=10, r=10, t=20, b=10),
                legend=dict(
                    orientation="h",
                    y=-0.15
                ),
                annotations=[dict(
                    text=f"{len(risk):,}<br>Buildings",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(size=16)
                )]
            )

            st.plotly_chart(
                fig,
                width="stretch",
                key="overview_risk"
            )

            st.caption("Fixed historical risk assessment.")

    # TOP INSPECTION PRIORITIES

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.subheader("Top Inspection Priorities")

            top = (
                risk.dropna(
                    subset=["composite_risk_score"]
                )
                .sort_values(
                    ["composite_risk_score", "global_risk_rank"],
                    ascending=[False, True]
                )
                .head(5)
                .copy()
            )

            if top.empty:

                st.info("No scored buildings available.")

            else:

                top["composite_risk_score"] = (
                    top["composite_risk_score"].round(2)
                )

                st.dataframe(
                    top[[
                        "global_risk_rank",
                        "building_id",
                        "composite_risk_score",
                        "inspection_priority"
                    ]].rename(columns={
                        "global_risk_rank": "Global Rank",
                        "building_id": "Building",
                        "composite_risk_score": "Risk Score",
                        "inspection_priority": "Priority"
                    }),
                    hide_index=True,
                    width="stretch"
                )

                st.caption(
                    "Global risk ranks remain unchanged "
                    "when the portfolio is filtered."
                )

    # ANOMALY SUMMARY

    with right:

        with st.container(border=True):

            st.subheader("Anomaly Summary")

            evaluated = int(severity.sum())

            candidates = int(
                severity["High"] + severity["Critical"]
            )

            rate = (
                candidates / evaluated * 100
                if evaluated else 0
            )

            if not evaluated:

                st.info("No evaluated hourly records available.")

            else:

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Anomaly Candidates",
                    f"{candidates:,}"
                )

                c2.metric(
                    "Anomaly Rate",
                    f"{rate:.2f}%"
                )

                c3.metric(
                    "Critical",
                    f"{severity['Critical']:,}"
                )

                fig = go.Figure(go.Bar(
                    x=severity.index,
                    y=severity.values,
                    marker_color=list(
                        _SEVERITY_COLORS.values()
                    ),
                    text=[
                        f"{value:,}"
                        for value in severity.values
                    ],
                    textposition="outside"
                ))

                fig.update_layout(
                    height=270,
                    margin=dict(l=10, r=10, t=25, b=15),
                    yaxis_title="Hourly Records"
                )

                st.plotly_chart(
                    fig,
                    width="stretch",
                    key="overview_anomalies"
                )

                st.caption(
                    f"Evaluated hourly records: {evaluated:,}. "
                    "High and Critical records are "
                    "classified as anomaly candidates."
                )
