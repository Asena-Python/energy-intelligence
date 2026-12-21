import numpy as np
import pandas as pd
import plotly.graph_objects as go

from app.performance_service import (
    get_performance_ranking
)


# ========================================================
# VISUALIZATION CONFIGURATION
# ========================================================

ABOVE_BENCHMARK_COLOR = "#F97316"
BELOW_BENCHMARK_COLOR = "#38D9A9"
BENCHMARK_COLOR = "#EAB308"

BACKGROUND_COLOR = "#172233"
TEXT_COLOR = "#F1F5F9"
GRID_COLOR = "rgba(148,163,184,0.12)"


# ========================================================
# EUI BENCHMARK COMPARISON CHART
# ========================================================

def create_eui_benchmark_chart(
    data,
    max_buildings=20
):
    """Compare buildings against their usage-category EUI median."""

    required_columns = {
        "building_id",
        "site_id",
        "primaryspaceusage",
        "adjusted_annual_eui",
        "category_median_eui",
        "eui_ratio",
        "floor_area_sqm",
        "electricity_completeness_pct"
    }

    missing_columns = (
        required_columns - set(data.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing performance columns: "
            f"{sorted(missing_columns)}"
        )

    if data.empty:
        raise ValueError(
            "No building performance records available."
        )

    if (
        isinstance(max_buildings, bool)
        or not isinstance(max_buildings, int)
        or max_buildings <= 0
    ):
        raise ValueError(
            "max_buildings must be a positive integer."
        )

    if (
        data["building_id"].isna().any()
        or data["building_id"].duplicated().any()
    ):
        raise ValueError(
            "Invalid or duplicate building identifiers."
        )

    chart_data = data.copy()

    # ========================================================
    # VALID BENCHMARK RECORDS
    # ========================================================

    numeric_columns = [
        "adjusted_annual_eui",
        "category_median_eui",
        "eui_ratio"
    ]

    for column in numeric_columns:

        chart_data[column] = pd.to_numeric(
            chart_data[column],
            errors="coerce"
        )

    valid_mask = (
        np.isfinite(
            chart_data["adjusted_annual_eui"]
        )
        & np.isfinite(
            chart_data["category_median_eui"]
        )
        & np.isfinite(
            chart_data["eui_ratio"]
        )
        & (chart_data["adjusted_annual_eui"] >= 0)
        & (chart_data["category_median_eui"] > 0)
        & (chart_data["eui_ratio"] >= 0)
    )

    valid_data = chart_data.loc[
        valid_mask
    ].copy()

    if valid_data.empty:
        raise ValueError(
            "No valid EUI benchmark records available."
        )

    total_buildings = len(chart_data)

    eligible_buildings = len(valid_data)

    above_benchmark = int(
        (valid_data["eui_ratio"] > 1).sum()
    )

    at_or_below_benchmark = int(
        (valid_data["eui_ratio"] <= 1).sum()
    )

    # ========================================================
    # SELECT BUILDINGS FOR DISPLAY
    # ========================================================

    ranking = get_performance_ranking(
        valid_data,
        indicator="eui_ratio",
        ascending=False,
        limit=max_buildings
    )

    ranking["benchmark_difference_pct"] = (
        ranking["eui_ratio"] - 1
    ) * 100

    ranking["benchmark_status"] = np.where(
        ranking["eui_ratio"] > 1,
        "Above Benchmark",
        "At or Below Benchmark"
    )

    # ========================================================
    # BUILD INTERACTIVE CHART
    # ========================================================

    fig = go.Figure()

    groups = [
        (
            "Above Benchmark",
            ABOVE_BENCHMARK_COLOR
        ),
        (
            "At or Below Benchmark",
            BELOW_BENCHMARK_COLOR
        )
    ]

    for status, color in groups:

        subset = ranking.loc[
            ranking["benchmark_status"] == status
        ]

        if subset.empty:
            continue

        custom_data = subset[
            [
                "site_id",
                "primaryspaceusage",
                "adjusted_annual_eui",
                "category_median_eui",
                "benchmark_difference_pct",
                "floor_area_sqm",
                "electricity_completeness_pct"
            ]
        ].to_numpy()

        fig.add_trace(
            go.Bar(
                x=subset["eui_ratio"],
                y=subset["building_id"],
                orientation="h",
                name=status,
                marker=dict(color=color),
                text=subset["eui_ratio"].map(
                    lambda value: f"{value:.2f}x"
                ),
                textposition="outside",
                cliponaxis=False,
                customdata=custom_data,
                hovertemplate=(
                    "Building: %{y}<br>"
                    "Site: %{customdata[0]}<br>"
                    "Building Type: %{customdata[1]}<br>"
                    "EUI Ratio: %{x:.3f}x<br>"
                    "Annual EUI: "
                    "%{customdata[2]:,.2f} kWh/m²/year<br>"
                    "Category Median EUI: "
                    "%{customdata[3]:,.2f} kWh/m²/year<br>"
                    "Benchmark Difference: "
                    "%{customdata[4]:+.2f}%<br>"
                    "Floor Area: "
                    "%{customdata[5]:,.2f} m²<br>"
                    "Electricity Completeness: "
                    "%{customdata[6]:.2f}%"
                    "<extra></extra>"
                )
            )
        )

    # ========================================================
    # CATEGORY MEDIAN REFERENCE
    # ========================================================

    fig.add_vline(
        x=1.0,
        line_width=2,
        line_dash="dash",
        line_color=BENCHMARK_COLOR,
        annotation_text="Category Median (1.0x)",
        annotation_position="top right",
        annotation_font_color=BENCHMARK_COLOR
    )

    # ========================================================
    # CHART LAYOUT
    # ========================================================

    fig.update_layout(
        title="Building EUI Benchmark Comparison",
        template="plotly_dark",
        paper_bgcolor=BACKGROUND_COLOR,
        plot_bgcolor=BACKGROUND_COLOR,
        font=dict(color=TEXT_COLOR),
        height=max(
            400,
            180 + len(ranking) * 30
        ),
        barmode="overlay",
        bargap=0.30,
        hovermode="closest",
        dragmode="zoom",
        xaxis_title="EUI Benchmark Ratio",
        yaxis_title="Building",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.08,
            xanchor="right",
            x=1
        ),
        margin=dict(
            l=60,
            r=80,
            t=120,
            b=60
        ),
        meta={
            "total_buildings": total_buildings,
            "eligible_buildings": eligible_buildings,
            "excluded_buildings": (
                total_buildings - eligible_buildings
            ),
            "displayed_buildings": len(ranking),
            "omitted_eligible_buildings": (
                eligible_buildings - len(ranking)
            ),
            "above_benchmark_buildings": (
                above_benchmark
            ),
            "at_or_below_benchmark_buildings": (
                at_or_below_benchmark
            ),
            "benchmark_reference": 1.0,
            "selection_policy": (
                "Highest EUI benchmark ratios"
            )
        }
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        rangemode="tozero",
        ticksuffix="x"
    )

    fig.update_yaxes(
        type="category",
        categoryorder="array",
        categoryarray=ranking[
            "building_id"
        ].tolist(),
        autorange="reversed",
        automargin=True
    )

    return fig