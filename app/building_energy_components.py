"""Building-level energy performance visualization components."""

import numpy as np
import pandas as pd
import streamlit as st

from app.export_components import render_csv_download
from app.performance_export_service import (
    create_building_performance_export,
)

from app.building_detail_components import (
    format_building_value,
    format_building_text,
)


# ============================================================
# ENERGY PERFORMANCE INDICATOR CONFIGURATION
# ============================================================

ENERGY_INDICATOR_CONFIG = {
    "adjusted_annual_eui": {
        "label": "Annual EUI",
        "unit": "kWh/m²/year",
        "suffix": " kWh/m²/year",
        "group": "Energy Intensity",
    },
    "category_median_eui": {
        "label": "Category Median EUI",
        "unit": "kWh/m²/year",
        "suffix": " kWh/m²/year",
        "group": "Energy Intensity",
    },
    "eui_ratio": {
        "label": "EUI Benchmark Ratio",
        "unit": "ratio",
        "suffix": "x",
        "group": "Energy Intensity",
    },
    "base_load_ratio_pct": {
        "label": "Base Load Ratio",
        "unit": "%",
        "suffix": "%",
        "group": "Base Load",
    },
    "eda_base_load_excess_pp": {
        "label": "Base Load Excess",
        "unit": "percentage points",
        "suffix": " pp",
        "group": "Base Load",
    },
    "peak_power_kw": {
        "label": "Peak Demand",
        "unit": "kW",
        "suffix": " kW",
        "group": "Demand Performance",
    },
    "eda_peak_to_p99_ratio": {
        "label": "Peak-to-P99 Ratio",
        "unit": "ratio",
        "suffix": "x",
        "group": "Demand Performance",
    },
    "load_factor_pct": {
        "label": "Load Factor",
        "unit": "%",
        "suffix": "%",
        "group": "Demand Performance",
    },
    "electricity_completeness_pct": {
        "label": "Electricity Completeness",
        "unit": "%",
        "suffix": "%",
        "group": "Data Quality",
    },
}


ENERGY_INDICATOR_TABLE_COLUMNS = (
    "indicator",
    "label",
    "group",
    "value",
    "unit",
    "formatted_value",
    "availability",
)


# ============================================================
# ENERGY PERFORMANCE INDICATOR TABLE
# ============================================================

def get_building_energy_indicator_table(detail):
    """Prepare historical energy indicators for visualization."""

    energy = detail["energy"]

    missing_columns = [
        indicator
        for indicator in ENERGY_INDICATOR_CONFIG
        if indicator not in energy
    ]

    if missing_columns:

        raise ValueError(
            f"Missing energy indicators: {missing_columns}"
        )

    records = []

    for indicator, config in ENERGY_INDICATOR_CONFIG.items():

        value = energy[indicator]

        available = (
            value is not None
            and not pd.isna(value)
        )

        if available:

            value = float(value)

            if not np.isfinite(value):

                raise ValueError(
                    f"Non-finite energy indicator: {indicator}"
                )

        else:

            value = None

        records.append({
            "indicator": indicator,
            "label": config["label"],
            "group": config["group"],
            "value": value,
            "unit": config["unit"],
            "formatted_value": format_building_value(
                value,
                decimals=2,
                suffix=config["suffix"],
            ),
            "availability": (
                "Available"
                if available
                else "Unavailable"
            ),
        })

    result = pd.DataFrame(
        records,
        columns=ENERGY_INDICATOR_TABLE_COLUMNS,
    )

    available_count = int(
        result["availability"].eq("Available").sum()
    )

    if available_count != energy["available_energy_indicators"]:

        raise ValueError(
            "Energy indicator availability count mismatch."
        )

    return result



# ============================================================
# ENERGY INTENSITY AND BENCHMARK ANALYSIS
# ============================================================

def get_energy_benchmark_interpretation(energy):
    """Interpret historical energy intensity benchmark results."""

    status = energy["eui_benchmark_status"]
    deviation = energy["eui_deviation_pct"]

    if status == "Unavailable" or deviation is None:

        return (
            "Energy intensity benchmark comparison is unavailable. "
            "Review building metadata and reference data coverage."
        )

    if status == "Above Benchmark":

        return (
            "The building's annual electricity use intensity "
            f"is {abs(deviation):.2f}% above its category median. "
            "Further engineering investigation is recommended."
        )

    if status == "Below Benchmark":

        return (
            "The building's annual electricity use intensity "
            f"is {abs(deviation):.2f}% below its category median. "
            "This does not independently confirm energy efficiency."
        )

    if status == "At Benchmark":

        return (
            "The building's annual electricity use intensity "
            "is approximately equal to its category median."
        )

    raise ValueError(
        f"Unsupported EUI benchmark status: {status}"
    )


def render_building_energy_intensity(detail):
    """Render historical energy intensity and benchmark indicators."""

    energy = detail["energy"]

    st.subheader(
        "Energy Intensity & Benchmark Analysis"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Annual EUI",
            format_building_value(
                energy["adjusted_annual_eui"],
                suffix=" kWh/m²/year",
            ),
            border=True,
            help=(
                "Adjusted annual electricity consumption "
                "per square meter of building floor area."
            ),
        )

        st.metric(
            "EUI Benchmark Ratio",
            format_building_value(
                energy["eui_ratio"],
                suffix="x",
            ),
            border=True,
            help=(
                "Building annual EUI divided by "
                "its building category median EUI."
            ),
        )

    with col2:

        st.metric(
            "Category Median EUI",
            format_building_value(
                energy["category_median_eui"],
                suffix=" kWh/m²/year",
            ),
            border=True,
        )

        deviation = energy["eui_deviation_pct"]

        deviation_text = (
            f"{deviation:+.2f}%"
            if deviation is not None
            else "N/A"
        )

        st.metric(
            "Benchmark Deviation",
            deviation_text,
            border=True,
            help=(
                "Percentage difference relative to "
                "the building category median EUI."
            ),
        )

    status = energy["eui_benchmark_status"]

    interpretation = get_energy_benchmark_interpretation(
        energy
    )

    st.markdown(
        "**Benchmark Status:** "
        + format_building_text(status)
    )

    if status == "Above Benchmark":

        st.warning(interpretation)

    elif status == "Unavailable":

        st.info(interpretation)

    else:

        st.info(interpretation)

    st.caption(
        "Benchmark deviation does not represent confirmed "
        "energy waste or potential savings. Building operation, "
        "occupancy, climate and meter quality should be "
        "considered during engineering assessment."
    )

    st.caption(
        "Historical energy intensity indicators are independent "
        "of the selected date range."
    )

    return {
        "building_id": detail["building_id"],
        "adjusted_annual_eui": energy["adjusted_annual_eui"],
        "category_median_eui": energy["category_median_eui"],
        "eui_ratio": energy["eui_ratio"],
        "eui_deviation_pct": deviation,
        "eui_benchmark_status": status,
        "interpretation": interpretation,
    }



# ============================================================
# BASE LOAD AND DEMAND ANALYSIS
# ============================================================

BASE_LOAD_DEMAND_INDICATORS = (
    "base_load_ratio_pct",
    "eda_base_load_excess_pp",
    "peak_power_kw",
    "eda_peak_to_p99_ratio",
    "load_factor_pct",
)


def get_base_load_interpretation(energy):
    """Interpret historical base load benchmark deviation."""

    excess = energy["eda_base_load_excess_pp"]

    if excess is None or pd.isna(excess):

        return (
            "Base load benchmark comparison is unavailable. "
            "Review historical consumption and reference coverage."
        )

    if not np.isfinite(excess):

        raise ValueError("Non-finite base load excess.")

    if excess > 1e-6:

        return (
            f"The building's base load ratio is {excess:.2f} "
            "percentage points above its category reference. "
            "Review operating schedules, standby consumption "
            "and equipment running outside occupied hours."
        )

    if excess < -1e-6:

        return (
            f"The building's base load ratio is {abs(excess):.2f} "
            "percentage points below its category reference. "
            "This does not independently confirm efficient operation."
        )

    return (
        "The building's base load ratio is approximately "
        "equal to its category reference."
    )


def render_building_base_load_demand(detail):
    """Render historical base load and demand performance."""

    energy = detail["energy"]

    st.subheader("Base Load & Demand Analysis")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Base Load Ratio",
            format_building_value(
                energy["base_load_ratio_pct"],
                suffix="%",
            ),
            border=True,
            help=(
                "Historical base load relative to "
                "average electricity demand."
            ),
        )

    with col2:

        excess = energy["eda_base_load_excess_pp"]

        excess_text = (
            f"{excess:+.2f} pp"
            if excess is not None
            else "N/A"
        )

        st.metric(
            "Base Load Excess",
            excess_text,
            border=True,
            help=(
                "Base load ratio deviation from the category "
                "reference, expressed in percentage points."
            ),
        )

    interpretation = get_base_load_interpretation(
        energy
    )

    if excess is not None and excess > 1e-6:

        st.warning(interpretation)

    else:

        st.info(interpretation)

    st.markdown("#### Demand Performance")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Peak Demand",
            format_building_value(
                energy["peak_power_kw"],
                suffix=" kW",
            ),
            border=True,
            help=(
                "Maximum historical hourly average demand. "
                "This is not instantaneous maximum power."
            ),
        )

    with col2:

        st.metric(
            "Peak-to-P99 Ratio",
            format_building_value(
                energy["eda_peak_to_p99_ratio"],
                suffix="x",
            ),
            border=True,
            help=(
                "Historical peak demand divided by "
                "the 99th percentile demand."
            ),
        )

    with col3:

        st.metric(
            "Load Factor",
            format_building_value(
                energy["load_factor_pct"],
                suffix="%",
            ),
            border=True,
            help=(
                "Average demand divided by peak demand, "
                "expressed as a percentage."
            ),
        )

    st.caption(
        "Peak demand represents hourly average power, "
        "not instantaneous maximum power."
    )

    st.caption(
        "A high peak-to-P99 ratio may indicate isolated demand "
        "spikes. A low load factor may indicate variable demand. "
        "Neither indicator independently confirms equipment faults."
    )

    st.caption(
        "Demand values should be verified against meter units, "
        "scaling factors and building characteristics before "
        "equipment sizing or engineering decisions."
    )

    available_count = sum(
        energy[indicator] is not None
        and not pd.isna(energy[indicator])
        for indicator in BASE_LOAD_DEMAND_INDICATORS
    )

    st.caption(
        f"Available base load and demand indicators: "
        f"{available_count} / "
        f"{len(BASE_LOAD_DEMAND_INDICATORS)}"
    )

    if available_count < len(BASE_LOAD_DEMAND_INDICATORS):

        st.info(
            "Some historical base load or demand indicators "
            "are unavailable. Review data coverage before "
            "confirming engineering conclusions."
        )

    st.caption(
        "Historical indicators are independent "
        "of the selected date range."
    )

    return {
        "building_id": detail["building_id"],
        **{
            indicator: energy[indicator]
            for indicator in BASE_LOAD_DEMAND_INDICATORS
        },
        "available_indicators": available_count,
        "total_indicators": len(
            BASE_LOAD_DEMAND_INDICATORS
        ),
        "interpretation": interpretation,
    }



# ============================================================
# INTEGRATED ENERGY PERFORMANCE COMPONENT
# ============================================================

from app.chart_config import PLOTLY_CONFIG

from app.building_energy_charts import (
    create_building_eui_chart,
    create_building_base_load_chart,
    create_building_demand_chart,
)


def render_energy_chart(figure, key, unavailable_message):
    """Render an available chart or disclose missing data."""

    if figure is None:

        st.info(unavailable_message)

        return False

    st.plotly_chart(
        figure,
        width="stretch",
        config=PLOTLY_CONFIG,
        key=key,
    )

    return True


def render_building_energy_performance(detail):
    """Render the complete historical energy performance analysis."""

    building_id = detail["building_id"]

    energy = detail["energy"]

    indicator_table = get_building_energy_indicator_table(
        detail
    )

    st.header("Building Energy Performance")

    st.caption(
        f"{building_id} · Historical Energy Assessment"
    )

    quality = detail["assessment"]["eda_data_quality_category"]
    completeness = energy["electricity_completeness_pct"]

    if quality == "Critical":

        st.warning(
            "Critical historical electricity data quality. "
            "Electricity data completeness: "
            + format_building_value(
                completeness,
                suffix="%",
            )
            + ". Interpret historical energy indicators "
            "with caution and verify meter data before "
            "confirming engineering conclusions."
        )

    with st.expander("Export Building Performance"):

        st.caption(
            "Historical energy performance indicators. "
            "Independent of the selected operational date range."
        )

        payload = create_building_performance_export(
            building_ids=[building_id],
            building_id=building_id,
            site_id=detail["profile"]["site_id"],
        )

        render_csv_download(
            payload=payload,
            label="Download Building Performance CSV",
            key="download_detail_building_performance",
            help_text=(
                "Download historical energy performance "
                "for the selected building."
            ),
        )

    intensity_tab, demand_tab, indicators_tab = st.tabs([
        "Energy Intensity",
        "Base Load & Demand",
        "Detailed Indicators",
    ])

    chart_status = {}

    with intensity_tab:

        intensity = render_building_energy_intensity(
            detail
        )

        chart_status["eui"] = render_energy_chart(
            create_building_eui_chart(detail),
            key="building_detail_eui_chart",
            unavailable_message=(
                "Energy intensity chart is unavailable."
            ),
        )

    with demand_tab:

        demand = render_building_base_load_demand(
            detail
        )

        chart_status["base_load"] = render_energy_chart(
            create_building_base_load_chart(detail),
            key="building_detail_base_load_chart",
            unavailable_message=(
                "Base load benchmark chart is unavailable."
            ),
        )

        st.caption(
            "Category base load reference is derived from "
            "the stored base load ratio and benchmark deviation."
        )

        chart_status["demand"] = render_energy_chart(
            create_building_demand_chart(detail),
            key="building_detail_demand_chart",
            unavailable_message=(
                "Historical demand chart is unavailable."
            ),
        )

        st.caption(
            "Average demand is derived from historical "
            "peak demand and load factor."
        )

    with indicators_tab:

        st.subheader("Historical Energy Indicators")

        st.metric(
            "Available Energy Indicators",
            (
                f'{energy["available_energy_indicators"]} / '
                f'{energy["total_energy_indicators"]}'
            ),
            border=True,
        )

        st.progress(
            energy["energy_indicator_coverage_pct"] / 100,
            text=(
                "Energy Indicator Coverage: "
                + format_building_value(
                    energy["energy_indicator_coverage_pct"],
                    suffix="%",
                )
            ),
        )

        display_table = indicator_table[
            [
                "label",
                "group",
                "formatted_value",
                "availability",
            ]
        ].rename(columns={
            "label": "Indicator",
            "group": "Category",
            "formatted_value": "Value",
            "availability": "Availability",
        })

        st.dataframe(
            display_table,
            hide_index=True,
            width="stretch",
        )

        st.caption(
            "Unavailable indicators are displayed as N/A "
            "and are not replaced with zero."
        )

    st.caption(
        "Historical energy performance indicators support "
        "engineering screening and do not independently "
        "confirm energy waste or equipment faults."
    )

    return {
        "building_id": building_id,
        "intensity": intensity,
        "demand": demand,
        "indicator_table": indicator_table,
        "chart_status": chart_status,
        "available_energy_indicators":
            energy["available_energy_indicators"],
        "total_energy_indicators":
            energy["total_energy_indicators"],
    }
