import pandas as pd
import streamlit as st

from app.performance_service import (
    get_filtered_performance,
    calculate_performance_coverage,
    calculate_performance_summary
)

from app.performance_charts import (
    create_eui_benchmark_chart
)

from app.demand_comparison_charts import (
    create_base_load_comparison_chart,
    create_peak_demand_comparison_chart
)

from app.anomaly_comparison_charts import (
    create_anomaly_comparison_chart
)


# ========================================================
# CHART CONFIGURATION
# ========================================================

PLOTLY_CONFIG = {
    "displaylogo": False,
    "scrollZoom": True,
    "responsive": True
}


# ========================================================
# CHART RENDERING HELPER
# ========================================================

def render_comparison_chart(
    chart_function,
    data,
    max_buildings,
    chart_key
):

    try:

        fig = chart_function(
            data,
            max_buildings=max_buildings
        )

    except ValueError as exc:

        st.info(str(exc))

        return None

    meta = fig.layout.meta

    # ====================================================
    # SHARED VISUAL OPTIMIZATION
    # ====================================================

    has_legend = sum(
        trace.showlegend is not False
        for trace in fig.data
    ) > 1 and fig.layout.showlegend is not False

    fig.update_layout(
        title_text=None,
        margin=dict(
            l=60,
            r=100,
            t=75 if has_legend else 45,
            b=60
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.06,
            xanchor="right",
            x=1,
            traceorder="normal"
        )
    )

    # STANDARD HOVER STYLE

    hover_style = dict(
        bgcolor="#0D1420",
        bordercolor="#64748B",
        font=dict(
            color="#F1F5F9",
            size=13
        ),
        align="left",
        namelength=-1
    )

    fig.update_layout(
        hoverlabel=hover_style
    )

    fig.update_traces(hoverlabel=hover_style)

    # Move reference labels above the plotting area.

    for annotation in fig.layout.annotations:

        if (
            "Category Median" in str(annotation.text)
            or "Selected Median" in str(annotation.text)
        ):

            annotation.update(
                yref="paper",
                y=1.01,
                yanchor="bottom",
                xanchor="left",
                xshift=5,
                yshift=2,
                showarrow=False,
                font=dict(
                    size=12,
                    color="#EAB308"
                ),
                bgcolor="#172233",
                borderpad=3
            )


    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        key=chart_key,
        config=PLOTLY_CONFIG
    )

    st.caption(
        f"Displayed buildings: "
        f"{meta['displayed_buildings']:,} | "
        f"Valid buildings: "
        f"{meta['eligible_buildings']:,} | "
        f"Unavailable or invalid: "
        f"{meta['excluded_buildings']:,} | "
        f"Not displayed due to ranking limit: "
        f"{meta['omitted_eligible_buildings']:,}"
    )

    return meta


# ========================================================
# BUILDING PERFORMANCE DASHBOARD
# ========================================================

def render_performance_comparisons(
    building_ids=None
):

    st.subheader(
        "Building Energy Performance Comparison"
    )

    st.caption(
        "Historical energy performance and "
        "anomaly benchmarking across selected buildings."
    )

    # ====================================================
    # LOAD PERFORMANCE DATA
    # ====================================================

    try:

        with st.spinner(
            "Loading building performance indicators..."
        ):

            performance = get_filtered_performance(
                building_ids
            )

    except Exception as exc:

        st.error(
            f"Performance data loading failed: {exc}"
        )

        return

    if performance.empty:

        st.info(
            "No buildings match the current selection."
        )

        return

    summary = calculate_performance_summary(
        performance
    )

    coverage = calculate_performance_coverage(
        performance
    )

    # ====================================================
    # HISTORICAL DATA SCOPE
    # ====================================================

    st.info(
        "Performance comparisons use fixed historical "
        "EDA indicators and anomaly results from "
        "October–December 2017. Site, building type "
        "and building filters apply. The sidebar date "
        "range does not change these historical indicators."
    )

    # ====================================================
    # PORTFOLIO KPI CARDS
    # ====================================================

    anomaly_evaluated = int(
        performance["anomaly_rate_pct"]
        .between(0, 100)
        .mul(
            performance["critical_rate_pct"]
            .between(0, 100)
        )
        .mul(
            performance["critical_rate_pct"]
            <= performance["anomaly_rate_pct"]
        )
        .sum()
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Selected Buildings",
        f"{summary['total_buildings']:,}",
        border=True
    )

    col2.metric(
        "Monitoring Sites",
        f"{summary['total_sites']:,}",
        border=True
    )

    col3.metric(
        "Building Types",
        f"{summary['building_types']:,}",
        border=True
    )

    col4.metric(
        "Anomaly Evaluated",
        f"{anomaly_evaluated:,}",
        border=True
    )

    # ====================================================
    # DISPLAY LIMIT
    # ====================================================

    max_buildings = st.selectbox(
        "Maximum Buildings per Chart",
        options=[5, 10, 20, 30, 50],
        index=2,
        key="performance_comparison_limit"
    )

    st.caption(
        "Buildings are ranked independently for "
        "each performance indicator."
    )

    # ====================================================
    # PERFORMANCE COMPARISON TABS
    # ====================================================

    eui_tab, base_tab, peak_tab, anomaly_tab = st.tabs([
        "EUI Benchmark",
        "Base Load",
        "Peak Demand",
        "Anomaly Performance"
    ])

    # ====================================================
    # EUI BENCHMARK TAB
    # ====================================================

    with eui_tab:

        st.markdown(
            "#### EUI Benchmark Comparison"
        )

        st.caption(
            "Compare annual electricity use intensity "
            "against the median of each building's "
            "usage category."
        )

        meta = render_comparison_chart(
            create_eui_benchmark_chart,
            performance,
            max_buildings,
            "performance_eui_chart"
        )

        if meta is not None:

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Benchmark Available",
                f"{meta['eligible_buildings']:,}",
                border=True
            )

            col2.metric(
                "Above Benchmark",
                f"{meta['above_benchmark_buildings']:,}",
                border=True
            )

            col3.metric(
                "At or Below Benchmark",
                f"{meta['at_or_below_benchmark_buildings']:,}",
                border=True
            )

        st.caption(
            "An EUI ratio of 1.0x represents the "
            "building-type median. Values above 1.0x "
            "do not independently establish inefficiency."
        )

    # ====================================================
    # BASE LOAD TAB
    # ====================================================

    with base_tab:

        st.markdown(
            "#### Base Load Ratio Comparison"
        )

        st.caption(
            "Compare historical base load ratios "
            "across selected buildings."
        )

        meta = render_comparison_chart(
            create_base_load_comparison_chart,
            performance,
            max_buildings,
            "performance_base_load_chart"
        )

        if meta is not None:

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Median Base Load Ratio",
                f"{meta['median_value']:.2f}%",
                border=True
            )

            col2.metric(
                "Mean Base Load Ratio",
                f"{meta['mean_value']:.2f}%",
                border=True
            )

            col3.metric(
                "Maximum Base Load Ratio",
                f"{meta['maximum_value']:.2f}%",
                border=True
            )

        st.caption(
            "High base load ratios may reflect "
            "continuous operations or persistent loads. "
            "Building operating requirements must "
            "be considered."
        )

    # ====================================================
    # PEAK DEMAND TAB
    # ====================================================

    with peak_tab:

        st.markdown(
            "#### Peak Demand Comparison"
        )

        st.caption(
            "Compare historical maximum hourly "
            "average electricity demand."
        )

        meta = render_comparison_chart(
            create_peak_demand_comparison_chart,
            performance,
            max_buildings,
            "performance_peak_demand_chart"
        )

        if meta is not None:

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Median Peak Demand",
                f"{meta['median_value']:,.2f} kW",
                border=True
            )

            col2.metric(
                "Mean Peak Demand",
                f"{meta['mean_value']:,.2f} kW",
                border=True
            )

            col3.metric(
                "Maximum Peak Demand",
                f"{meta['maximum_value']:,.2f} kW",
                border=True
            )

        st.caption(
            "Peak demand is an absolute power indicator, "
            "not a size-normalized efficiency measure. "
            "Hourly average demand is not instantaneous "
            "electrical peak demand."
        )

    # ====================================================
    # ANOMALY PERFORMANCE TAB
    # ====================================================

    with anomaly_tab:

        st.markdown(
            "#### Anomaly Performance Comparison"
        )

        st.caption(
            "Compare High and Critical anomaly rates "
            "during the historical test period."
        )

        meta = render_comparison_chart(
            create_anomaly_comparison_chart,
            performance,
            max_buildings,
            "performance_anomaly_chart"
        )

        if meta is not None:

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Median Anomaly Rate",
                f"{meta['median_anomaly_rate_pct']:.2f}%",
                border=True
            )

            col2.metric(
                "Mean Anomaly Rate",
                f"{meta['mean_anomaly_rate_pct']:.2f}%",
                border=True
            )

            col3.metric(
                "Buildings with Critical Anomalies",
                f"{meta['buildings_with_critical_anomalies']:,}",
                border=True
            )

        st.caption(
            "High and Critical rates are mutually "
            "exclusive components of the total anomaly "
            "rate. Mean rates are unweighted building-level "
            "statistics, not portfolio-wide hourly rates."
        )

        st.caption(
            "Detected anomalies are inspection candidates, "
            "not confirmed equipment failures."
        )

    # ====================================================
    # PERFORMANCE DATA COVERAGE
    # ====================================================

    st.divider()

    with st.expander(
        "View Performance Indicator Coverage"
    ):

        coverage_display = coverage[
            [
                "indicator_label",
                "total_buildings",
                "available_buildings",
                "missing_buildings",
                "coverage_pct"
            ]
        ].rename(columns={
            "indicator_label": "Performance Indicator",
            "total_buildings": "Selected Buildings",
            "available_buildings": "Available",
            "missing_buildings": "Missing",
            "coverage_pct": "Coverage (%)"
        })

        st.dataframe(
            coverage_display.round(2),
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Coverage measures non-missing source "
            "indicators. Individual charts apply additional "
            "indicator validity checks."
        )

    # ====================================================
    # PERFORMANCE DATA TABLE
    # ====================================================

    with st.expander(
        "View Building Performance Data"
    ):

        st.dataframe(
            performance.round(3),
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Missing indicators are retained as unavailable "
            "values and are not replaced with zero."
        )

    # ====================================================
    # ENGINEERING METHODOLOGY
    # ====================================================

    with st.expander(
        "Performance Comparison Methodology"
    ):

        st.markdown(
            """
            **Energy Use Intensity**

            Annual electricity consumption intensity
            normalized by building floor area.

            **EUI Benchmark Ratio**

            Building EUI divided by the median EUI
            of its usage category.

            **Base Load Ratio**

            Historical base load ratio calculated
            during exploratory data analysis.

            **Peak Demand**

            Maximum hourly average electrical demand
            during the historical analysis period.

            **Anomaly Rate**

            Percentage of evaluated hourly records
            classified as High or Critical anomalies.

            **Critical Anomaly Rate**

            Percentage of evaluated hourly records
            classified as Critical anomalies.

            **Reference Values**

            The EUI reference is the original usage-category
            median. Other chart medians are calculated
            across all valid selected buildings, not only
            the displayed ranking.

            **Interpretation**

            Performance indicators support engineering
            investigations and inspection prioritization.
            They do not independently establish equipment
            failure, energy waste or achievable savings.
            """
        )