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

HIGH_COLOR = "#F97316"
CRITICAL_COLOR = "#EF4444"
REFERENCE_COLOR = "#EAB308"


# ========================================================
# ANOMALY PERFORMANCE COMPARISON
# ========================================================

def create_anomaly_comparison_chart(
    data,
    max_buildings=20
):
    """Compare historical building anomaly rates."""

    required_columns = {
        "building_id",
        "site_id",
        "primaryspaceusage",
        "anomaly_rate_pct",
        "critical_rate_pct",
        "test_coverage_pct",
        "composite_risk_score",
        "inspection_priority"
    }

    missing_columns = (
        required_columns - set(data.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing anomaly comparison columns: "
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

    # ====================================================
    # NUMERIC DATA VALIDATION
    # ====================================================

    numeric_columns = [
        "anomaly_rate_pct",
        "critical_rate_pct",
        "test_coverage_pct",
        "composite_risk_score"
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

    valid_mask = (
        chart_data["anomaly_rate_pct"].between(0, 100)
        & chart_data["critical_rate_pct"].between(0, 100)
        & (
            chart_data["critical_rate_pct"]
            <= chart_data["anomaly_rate_pct"]
        )
    )

    valid_data = chart_data.loc[
        valid_mask
    ].copy()

    if valid_data.empty:
        raise ValueError(
            "No valid anomaly performance records available."
        )

    # ====================================================
    # CALCULATE HIGH ANOMALY RATE
    # ====================================================

    valid_data["high_rate_pct"] = (
        valid_data["anomaly_rate_pct"]
        - valid_data["critical_rate_pct"]
    )

    # ====================================================
    # PORTFOLIO STATISTICS
    # ====================================================

    total_buildings = len(chart_data)

    eligible_buildings = len(valid_data)

    median_anomaly_rate = float(
        valid_data["anomaly_rate_pct"].median()
    )

    mean_anomaly_rate = float(
        valid_data["anomaly_rate_pct"].mean()
    )

    median_critical_rate = float(
        valid_data["critical_rate_pct"].median()
    )

    mean_critical_rate = float(
        valid_data["critical_rate_pct"].mean()
    )

    buildings_with_anomalies = int(
        (valid_data["anomaly_rate_pct"] > 0).sum()
    )

    buildings_with_critical_anomalies = int(
        (valid_data["critical_rate_pct"] > 0).sum()
    )

    # ====================================================
    # BUILDING RANKING
    # ====================================================

    ranking = get_performance_ranking(
        valid_data,
        indicator="anomaly_rate_pct",
        ascending=False,
        limit=max_buildings
    )

    # ====================================================
    # HOVER DATA FORMATTING
    # ====================================================

    def format_value(value, unit=""):

        if pd.isna(value):
            return "N/A"

        return f"{value:,.2f}{unit}"

    custom_data = pd.DataFrame({

        "site": ranking["site_id"],

        "building_type": ranking["primaryspaceusage"],

        "anomaly_rate": ranking[
            "anomaly_rate_pct"
        ].map(
            lambda value: format_value(value, "%")
        ),

        "high_rate": ranking[
            "high_rate_pct"
        ].map(
            lambda value: format_value(value, "%")
        ),

        "critical_rate": ranking[
            "critical_rate_pct"
        ].map(
            lambda value: format_value(value, "%")
        ),

        "test_coverage": ranking[
            "test_coverage_pct"
        ].map(
            lambda value: format_value(value, "%")
        ),

        "risk_score": ranking[
            "composite_risk_score"
        ].map(
            lambda value: format_value(value)
        ),

        "inspection_priority": ranking[
            "inspection_priority"
        ].fillna("N/A")

    }).to_numpy()

    hover_template = (
        "Building: %{y}<br>"
        "Site: %{customdata[0]}<br>"
        "Building Type: %{customdata[1]}<br>"
        "Total Anomaly Rate: %{customdata[2]}<br>"
        "High Anomaly Rate: %{customdata[3]}<br>"
        "Critical Anomaly Rate: %{customdata[4]}<br>"
        "Test Coverage: %{customdata[5]}<br>"
        "Composite Risk Score: %{customdata[6]}<br>"
        "Inspection Priority: %{customdata[7]}"
        "<extra></extra>"
    )

    # ====================================================
    # STACKED HORIZONTAL BAR CHART
    # ====================================================

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=ranking["high_rate_pct"],
            y=ranking["building_id"],
            orientation="h",
            name="High Anomalies",
            marker=dict(color=HIGH_COLOR),
            customdata=custom_data,
            hovertemplate=hover_template
        )
    )

    fig.add_trace(
        go.Bar(
            x=ranking["critical_rate_pct"],
            y=ranking["building_id"],
            orientation="h",
            name="Critical Anomalies",
            marker=dict(color=CRITICAL_COLOR),
            customdata=custom_data,
            hovertemplate=hover_template
        )
    )

    # ====================================================
    # TOTAL ANOMALY RATE LABELS
    # ====================================================

    fig.add_trace(
        go.Scatter(
            x=ranking["anomaly_rate_pct"],
            y=ranking["building_id"],
            mode="text",
            text=ranking["anomaly_rate_pct"].map(
                lambda value: f"{value:.2f}%"
            ),
            textposition="middle right",
            textfont=dict(
                color=TEXT_COLOR,
                size=12
            ),
            cliponaxis=False,
            showlegend=False,
            hoverinfo="skip",
            name="Total Anomaly Rate"
        )
    )

    # ====================================================
    # SELECTED PORTFOLIO MEDIAN
    # ====================================================

    fig.add_vline(
        x=median_anomaly_rate,
        line_width=2,
        line_dash="dash",
        line_color=REFERENCE_COLOR,
        annotation_text=(
            f"Selected Median: "
            f"{median_anomaly_rate:.2f}%"
        ),
        annotation_position="top right",
        annotation_font_color=REFERENCE_COLOR
    )

    # ====================================================
    # CHART LAYOUT
    # ====================================================

    fig.update_layout(
        title="Building Anomaly Performance Comparison",
        template="plotly_dark",
        paper_bgcolor=BACKGROUND_COLOR,
        plot_bgcolor=BACKGROUND_COLOR,
        font=dict(color=TEXT_COLOR),

        height=max(
            400,
            180 + len(ranking) * 30
        ),

        barmode="stack",
        bargap=0.30,
        hovermode="closest",
        dragmode="zoom",

        xaxis_title="Anomaly Rate (%)",
        yaxis_title="Building",

        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.08,
            xanchor="right",
            x=1
        ),

        legend_itemclick=False,
        legend_itemdoubleclick=False,

        margin=dict(
            l=60,
            r=100,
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

            "buildings_with_anomalies": (
                buildings_with_anomalies
            ),

            "buildings_with_critical_anomalies": (
                buildings_with_critical_anomalies
            ),

            "median_anomaly_rate_pct": (
                median_anomaly_rate
            ),

            "mean_anomaly_rate_pct": (
                mean_anomaly_rate
            ),

            "median_critical_rate_pct": (
                median_critical_rate
            ),

            "mean_critical_rate_pct": (
                mean_critical_rate
            ),

            "evaluation_period": (
                "2017-10-01 to 2017-12-31"
            ),

            "reference_scope": (
                "All valid selected buildings"
            ),

            "selection_policy": (
                "Highest total anomaly rates"
            ),

            "aggregation_policy": (
                "Unweighted building-level statistics"
            )
        }
    )

    # ====================================================
    # AXIS CONFIGURATION
    # ====================================================

    maximum_displayed_rate = float(
        ranking["anomaly_rate_pct"].max()
    )

    upper_bound = min(
        110,
        max(
            5,
            maximum_displayed_rate * 1.15,
            median_anomaly_rate * 1.15
        )
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        range=[0, upper_bound],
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