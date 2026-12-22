"""Building-level historical energy performance charts."""

import numpy as np
import plotly.graph_objects as go

from app.chart_config import apply_chart_style


BUILDING_COLOR = "#38D9A9"
REFERENCE_COLOR = "#60A5FA"
ELEVATED_COLOR = "#F97316"


# ============================================================
# SHARED CHART FOUNDATION
# ============================================================

def create_energy_comparison_chart(
    labels,
    values,
    colors,
    title,
    unit,
):
    """Create a comparison chart without imputing missing values."""

    if not (
        len(labels) == len(values) == len(colors)
    ):
        raise ValueError("Chart input length mismatch.")

    records = []

    for label, value, color in zip(
        labels,
        values,
        colors,
    ):

        if value is None:
            continue

        value = float(value)

        if not np.isfinite(value):
            raise ValueError(
                f"Non-finite chart value: {label}"
            )

        if value < 0:
            raise ValueError(
                f"Negative chart value: {label}"
            )

        records.append((label, value, color))

    if not records:
        return None

    figure = go.Figure()

    figure.add_trace(
        go.Bar(
            x=[record[0] for record in records],
            y=[record[1] for record in records],
            marker_color=[
                record[2] for record in records
            ],
            text=[
                f"{record[1]:,.2f}"
                for record in records
            ],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "%{x}<br>"
                "%{y:,.2f} "
                + unit
                + "<extra></extra>"
            ),
        )
    )

    apply_chart_style(figure)

    figure.update_layout(
        title=title,
        height=360,
        showlegend=False,
        bargap=0.45,
        xaxis_title=None,
        yaxis_title=unit,
    )

    maximum = max(
        record[1] for record in records
    )

    figure.update_yaxes(
        range=[
            0,
            maximum * 1.20 if maximum > 0 else 1,
        ],
        rangemode="tozero",
    )

    return figure


# ============================================================
# ENERGY INTENSITY BENCHMARK
# ============================================================

def create_building_eui_chart(detail):
    """Compare annual building EUI with its category median."""

    energy = detail["energy"]

    building_eui = energy["adjusted_annual_eui"]
    reference_eui = energy["category_median_eui"]

    color = (
        ELEVATED_COLOR
        if energy["eui_benchmark_status"]
        == "Above Benchmark"
        else BUILDING_COLOR
    )

    return create_energy_comparison_chart(
        labels=[
            "Selected Building",
            "Category Median",
        ],
        values=[
            building_eui,
            reference_eui,
        ],
        colors=[
            color,
            REFERENCE_COLOR,
        ],
        title="Energy Intensity Benchmark",
        unit="kWh/m²/year",
    )


# ============================================================
# BASE LOAD BENCHMARK
# ============================================================

def get_base_load_reference(detail):
    """Recover the category reference from stored EDA indicators."""

    energy = detail["energy"]

    ratio = energy["base_load_ratio_pct"]
    excess = energy["eda_base_load_excess_pp"]

    if ratio is None or excess is None:
        return None

    reference = float(ratio) - float(excess)

    if not np.isfinite(reference):
        raise ValueError(
            "Non-finite base load reference."
        )

    if reference < -1e-6 or reference > 100 + 1e-6:
        raise ValueError(
            "Invalid base load reference."
        )

    return float(np.clip(reference, 0, 100))


def create_building_base_load_chart(detail):
    """Compare building base load with its category reference."""

    energy = detail["energy"]

    ratio = energy["base_load_ratio_pct"]
    excess = energy["eda_base_load_excess_pp"]

    reference = get_base_load_reference(detail)

    color = (
        ELEVATED_COLOR
        if excess is not None and excess > 1e-6
        else BUILDING_COLOR
    )

    return create_energy_comparison_chart(
        labels=[
            "Selected Building",
            "Category Reference",
        ],
        values=[
            ratio,
            reference,
        ],
        colors=[
            color,
            REFERENCE_COLOR,
        ],
        title="Base Load Benchmark",
        unit="%",
    )


# ============================================================
# DEMAND PERFORMANCE
# ============================================================

def get_historical_average_demand(detail):
    """Derive average demand from peak demand and load factor."""

    energy = detail["energy"]

    peak = energy["peak_power_kw"]
    load_factor = energy["load_factor_pct"]

    if peak is None or load_factor is None:
        return None

    peak = float(peak)
    load_factor = float(load_factor)

    if not (
        np.isfinite(peak)
        and np.isfinite(load_factor)
    ):
        raise ValueError(
            "Non-finite demand indicator."
        )

    if peak < 0 or not 0 <= load_factor <= 100:
        raise ValueError(
            "Invalid demand indicator."
        )

    return peak * load_factor / 100


def create_building_demand_chart(detail):
    """Compare peak and derived historical average demand."""

    energy = detail["energy"]

    average = get_historical_average_demand(
        detail
    )

    return create_energy_comparison_chart(
        labels=[
            "Peak Demand",
            "Derived Average Demand",
        ],
        values=[
            energy["peak_power_kw"],
            average,
        ],
        colors=[
            REFERENCE_COLOR,
            BUILDING_COLOR,
        ],
        title="Historical Demand Performance",
        unit="kW",
    )
