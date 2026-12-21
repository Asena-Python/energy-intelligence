import numpy as np
import pandas as pd
import plotly.graph_objects as go

from app.performance_service import (
    get_performance_ranking
)


# ========================================================
# VISUALIZATION CONFIGURATION
# ========================================================

BACKGROUND_COLOR = "#172233"
TEXT_COLOR = "#F1F5F9"
GRID_COLOR = "rgba(148,163,184,0.12)"

BASE_LOAD_COLOR = "#38D9A9"
PEAK_DEMAND_COLOR = "#60A5FA"


DEMAND_INDICATORS = {
    "base_load_ratio_pct": {
        "title": "Building Base Load Ratio Comparison",
        "axis_title": "Base Load Ratio (%)",
        "label": "Base Load Ratio",
        "unit": "%",
        "color": BASE_LOAD_COLOR,
        "maximum": 100
    },
    "peak_power_kw": {
        "title": "Building Peak Demand Comparison",
        "axis_title": "Peak Demand (kW)",
        "label": "Peak Demand",
        "unit": " kW",
        "color": PEAK_DEMAND_COLOR,
        "maximum": None
    }
}


# ========================================================
# GENERIC DEMAND COMPARISON CHART
# ========================================================

def create_demand_comparison_chart(
    data,
    indicator,
    max_buildings=20
):
    """Compare historical building demand indicators."""

    if indicator not in DEMAND_INDICATORS:
        raise ValueError(
            f"Unsupported demand indicator: {indicator}"
        )

    required_columns = {
        "building_id",
        "site_id",
        "primaryspaceusage",
        "floor_area_sqm",
        "base_load_ratio_pct",
        "peak_power_kw",
        "load_factor_pct",
        "electricity_completeness_pct"
    }

    missing_columns = (
        required_columns - set(data.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing demand columns: "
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

    config = DEMAND_INDICATORS[indicator]

    chart_data = data.copy()

    numeric_columns = [
        "floor_area_sqm",
        "base_load_ratio_pct",
        "peak_power_kw",
        "load_factor_pct",
        "electricity_completeness_pct"
    ]

    for column in numeric_columns:

        chart_data[column] = (
            pd.to_numeric(
                chart_data[column],
                errors="coerce"
            )
            .replace(
                [np.inf, -np.inf],
                np.nan
            )
        )

    # ========================================================
    # VALID INDICATOR RECORDS
    # ========================================================

    valid_mask = (
        chart_data[indicator].notna()
        & (chart_data[indicator] >= 0)
    )

    if config["maximum"] is not None:

        valid_mask &= (
            chart_data[indicator]
            <= config["maximum"]
        )

    valid_data = chart_data.loc[
        valid_mask
    ].copy()

    if valid_data.empty:
        raise ValueError(
            f"No valid {config['label']} records available."
        )

    # ========================================================
    # PORTFOLIO STATISTICS
    # ========================================================

    total_buildings = len(chart_data)

    eligible_buildings = len(valid_data)

    median_value = float(
        valid_data[indicator].median()
    )

    mean_value = float(
        valid_data[indicator].mean()
    )

    maximum_value = float(
        valid_data[indicator].max()
    )

    # ========================================================
    # BUILDING RANKING
    # ========================================================

    ranking = get_performance_ranking(
        valid_data,
        indicator=indicator,
        ascending=False,
        limit=max_buildings
    )

    # ========================================================
    # HOVER DATA FORMATTING
    # ========================================================

    def format_value(value, unit=""):

        if pd.isna(value):
            return "N/A"

        return f"{value:,.2f}{unit}"

    custom_data = pd.DataFrame({
        "site": ranking["site_id"],
        "building_type": ranking["primaryspaceusage"],

        "floor_area": ranking["floor_area_sqm"].map(
            lambda value: format_value(value, " m²")
        ),

        "base_load": ranking["base_load_ratio_pct"].map(
            lambda value: format_value(value, "%")
        ),

        "peak_demand": ranking["peak_power_kw"].map(
            lambda value: format_value(value, " kW")
        ),

        "load_factor": ranking["load_factor_pct"].map(
            lambda value: format_value(value, "%")
        ),

        "completeness": ranking[
            "electricity_completeness_pct"
        ].map(
            lambda value: format_value(value, "%")
        )
    }).to_numpy()

    # ========================================================
    # INTERACTIVE COMPARISON CHART
    # ========================================================

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=ranking[indicator],
            y=ranking["building_id"],
            orientation="h",
            name=config["label"],
            marker=dict(
                color=config["color"]
            ),
            text=ranking[indicator].map(
                lambda value: (
                    f"{value:,.2f}{config['unit']}"
                )
            ),
            textposition="outside",
            cliponaxis=False,
            customdata=custom_data,
            hovertemplate=(
                "Building: %{y}<br>"
                "Site: %{customdata[0]}<br>"
                "Building Type: %{customdata[1]}<br>"
                "Floor Area: %{customdata[2]}<br>"
                "Base Load Ratio: %{customdata[3]}<br>"
                "Peak Demand: %{customdata[4]}<br>"
                "Load Factor: %{customdata[5]}<br>"
                "Electricity Completeness: "
                "%{customdata[6]}"
                "<extra></extra>"
            )
        )
    )

    # ========================================================
    # SELECTED PORTFOLIO MEDIAN
    # ========================================================

    fig.add_vline(
        x=median_value,
        line_width=2,
        line_dash="dash",
        line_color="#EAB308",
        annotation_text=(
            f"Selected Median: "
            f"{median_value:,.2f}{config['unit']}"
        ),
        annotation_position="top right",
        annotation_font_color="#EAB308"
    )

    # ========================================================
    # CHART LAYOUT
    # ========================================================

    fig.update_layout(
        title=config["title"],
        template="plotly_dark",
        paper_bgcolor=BACKGROUND_COLOR,
        plot_bgcolor=BACKGROUND_COLOR,
        font=dict(color=TEXT_COLOR),
        height=max(
            400,
            180 + len(ranking) * 30
        ),
        bargap=0.30,
        hovermode="closest",
        dragmode="zoom",
        xaxis_title=config["axis_title"],
        yaxis_title="Building",
        showlegend=False,
        margin=dict(
            l=60,
            r=100,
            t=100,
            b=60
        ),
        meta={
            "indicator": indicator,
            "unit": config["unit"].strip(),
            "total_buildings": total_buildings,
            "eligible_buildings": eligible_buildings,
            "excluded_buildings": (
                total_buildings - eligible_buildings
            ),
            "displayed_buildings": len(ranking),
            "omitted_eligible_buildings": (
                eligible_buildings - len(ranking)
            ),
            "median_value": median_value,
            "mean_value": mean_value,
            "maximum_value": maximum_value,
            "reference_scope": (
                "All valid selected buildings"
            ),
            "selection_policy": (
                "Highest indicator values"
            )
        }
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        rangemode="tozero"
    )

    if indicator == "base_load_ratio_pct":

        fig.update_xaxes(
            range=[0, 110],
            tickvals=[0, 20, 40, 60, 80, 100],
            ticksuffix="%"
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


# ========================================================
# BASE LOAD COMPARISON
# ========================================================

def create_base_load_comparison_chart(
    data,
    max_buildings=20
):

    return create_demand_comparison_chart(
        data=data,
        indicator="base_load_ratio_pct",
        max_buildings=max_buildings
    )


# ========================================================
# PEAK DEMAND COMPARISON
# ========================================================

def create_peak_demand_comparison_chart(
    data,
    max_buildings=20
):

    return create_demand_comparison_chart(
        data=data,
        indicator="peak_power_kw",
        max_buildings=max_buildings
    )