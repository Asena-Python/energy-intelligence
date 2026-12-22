"""Interactive charts for engineering inspection recommendations."""

import plotly.graph_objects as go

from app.chart_config import (
    CHART_BACKGROUND,
    CHART_TEXT_COLOR,
)

from app.recommendation_service import (
    calculate_recommendation_summary,
)


RECOMMENDATION_GROUP_COLORS = {
    "General Inspection Action": "#60A5FA",
    "Risk Driver Recommendation": "#38D9A9",
    "Data Quality Action": "#94A3B8",
    "Assessment Confidence": "#EAB308",
}


def create_recommendation_composition_chart(inventory):
    """Visualize the composition of recommended actions."""

    summary = calculate_recommendation_summary(inventory)

    labels = [
        "General Inspection Action",
        "Risk Driver Recommendation",
        "Data Quality Action",
        "Assessment Confidence",
    ]

    values = [
        summary["general_inspection_actions"],
        summary["risk_driver_actions"],
        summary["data_quality_actions"],
        summary["assessment_confidence_actions"],
    ]

    total = summary["total_recommended_actions"]

    fig = go.Figure()

    if total > 0:

        fig.add_trace(
            go.Pie(
                labels=labels,
                values=values,
                hole=0.65,
                sort=False,
                direction="clockwise",
                marker=dict(
                    colors=[
                        RECOMMENDATION_GROUP_COLORS[label]
                        for label in labels
                    ],
                    line=dict(
                        color=CHART_BACKGROUND,
                        width=2,
                    ),
                ),
                textinfo="percent",
                textposition="inside",
                hovertemplate=(
                    "<b>%{label}</b><br>"
                    "Recommended actions: %{value:,}<br>"
                    "Share of actions: %{percent:.2%}"
                    "<extra></extra>"
                ),
            )
        )

        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            text=(
                f"<b>{total:,}</b>"
                "<br><span style='font-size:12px'>"
                "Total Actions</span>"
            ),
            showarrow=False,
            font=dict(
                size=24,
                color=CHART_TEXT_COLOR,
            ),
        )

    else:

        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            text="No recommended actions available.",
            showarrow=False,
            font=dict(
                size=14,
                color=CHART_TEXT_COLOR,
            ),
        )

    fig.update_layout(
        title=dict(
            text="Engineering Action Composition",
            x=0.02,
        ),
        height=440,
        paper_bgcolor=CHART_BACKGROUND,
        plot_bgcolor=CHART_BACKGROUND,
        font=dict(color=CHART_TEXT_COLOR),
        showlegend=total > 0,
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=-0.08,
            yanchor="top",
            font=dict(size=11),
        ),
        margin=dict(
            l=30,
            r=30,
            t=65,
            b=100,
        ),
        meta=dict(
            total_actions=total,
            total_buildings=summary["total_buildings"],
        ),
    )

    return fig


from app.recommendation_service import (
    calculate_recommendation_distribution,
)

from app.risk_driver_service import (
    RISK_DRIVER_CONFIG,
    RISK_GROUP_COLORS,
)

from app.chart_config import CHART_GRID_COLOR


def create_driver_recommendation_chart(inventory):
    """Visualize the frequency of risk driver recommendations."""

    distribution = calculate_recommendation_distribution(
        inventory
    )

    drivers = distribution.loc[
        distribution["action_group"]
        .eq("Risk Driver Recommendation")
    ].copy()

    driver_lookup = {
        config["label"]: config
        for config in RISK_DRIVER_CONFIG.values()
    }

    drivers["risk_group"] = drivers["risk_driver"].map(
        lambda label: driver_lookup[label]["group"]
    )

    drivers["color"] = drivers["risk_group"].map(
        RISK_GROUP_COLORS
    )

    drivers = drivers.sort_values(
        ["building_count", "risk_driver"],
        ascending=[True, False],
    )

    fig = go.Figure()

    if not drivers.empty:

        customdata = drivers[[
            "portfolio_share_pct",
            "critical_buildings",
            "high_risk_buildings",
            "priority_inspection_buildings",
            "risk_group",
        ]].to_numpy()

        fig.add_trace(
            go.Bar(
                x=drivers["building_count"].tolist(),
                y=drivers["risk_driver"].tolist(),
                orientation="h",
                marker=dict(
                    color=drivers["color"].tolist(),
                    line=dict(width=0),
                ),
                text=[
                    f"{count:,}"
                    for count in drivers["building_count"]
                ],
                textposition="outside",
                cliponaxis=False,
                customdata=customdata,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Risk group: %{customdata[4]}<br>"
                    "Buildings: %{x:,}<br>"
                    "Portfolio share: %{customdata[0]:.2f}%<br>"
                    "Critical buildings: %{customdata[1]:,}<br>"
                    "High priority buildings: %{customdata[2]:,}<br>"
                    "Priority inspection buildings: "
                    "%{customdata[3]:,}"
                    "<extra></extra>"
                ),
                showlegend=False,
            )
        )

        fig.update_xaxes(
            range=[
                0,
                float(drivers["building_count"].max()) * 1.20,
            ]
        )

    else:

        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            text="No risk driver recommendations available.",
            showarrow=False,
            font=dict(
                size=14,
                color=CHART_TEXT_COLOR,
            ),
        )

    fig.update_layout(
        title=dict(
            text="Risk Driver Recommendation Distribution",
            x=0.02,
        ),
        height=460,
        paper_bgcolor=CHART_BACKGROUND,
        plot_bgcolor=CHART_BACKGROUND,
        font=dict(color=CHART_TEXT_COLOR),
        showlegend=False,
        bargap=0.30,
        margin=dict(
            l=30,
            r=70,
            t=65,
            b=60,
        ),
        xaxis=dict(
            title="Number of Buildings",
            gridcolor=CHART_GRID_COLOR,
            zeroline=False,
            rangemode="tozero",
            visible=not drivers.empty,
        ),
        yaxis=dict(
            title=None,
            showgrid=False,
            automargin=True,
            visible=not drivers.empty,
            categoryorder="array",
            categoryarray=drivers["risk_driver"].tolist(),
        ),
        meta=dict(
            total_buildings=len(inventory),
            total_driver_actions=int(
                drivers["building_count"].sum()
            ),
            displayed_risk_drivers=len(drivers),
        ),
    )

    return fig
