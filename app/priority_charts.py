"""Interactive inspection priority visualizations."""

import plotly.graph_objects as go

from app.priority_service import (
    calculate_priority_distribution,
    PRIORITY_LEVELS,
)

from app.chart_config import apply_chart_style


def create_priority_distribution_chart(inventory):
    """Visualize inspection priorities for the selected portfolio."""

    if inventory.empty:
        raise ValueError(
            "No buildings available for priority visualization."
        )

    distribution = calculate_priority_distribution(
        inventory
    )

    total = int(distribution["building_count"].sum())

    scored = int(distribution["scored_buildings"].sum())

    priority_count = int(
        distribution["priority_inspection_buildings"].sum()
    )

    labels = [
        f"{count:,} ({share:.1f}%)"
        for count, share in zip(
            distribution["building_count"],
            distribution["portfolio_share_pct"]
        )
    ]

    custom_data = [
        [
            float(row.portfolio_share_pct),
            int(row.scored_buildings),
            int(row.complete_assessments),
            int(row.partial_assessments),
            int(row.unscored_buildings),
            int(row.data_review_buildings),
            int(row.confidence_review_buildings),
            str(row.inspection_action),
        ]
        for row in distribution.itertuples(index=False)
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=distribution["building_count"],
            y=distribution["inspection_priority"],
            orientation="h",
            name="Buildings",
            marker={
                "color": distribution["priority_color"].tolist(),
                "line": {
                    "color": "#172233",
                    "width": 1
                }
            },
            text=labels,
            textposition="outside",
            cliponaxis=False,
            customdata=custom_data,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Buildings: %{x:,}<br>"
                "Portfolio Share: %{customdata[0]:.2f}%<br>"
                "Scored Buildings: %{customdata[1]:,}<br>"
                "Complete Assessments: %{customdata[2]:,}<br>"
                "Partial Assessments: %{customdata[3]:,}<br>"
                "Unscored Buildings: %{customdata[4]:,}<br>"
                "Data Review Required: %{customdata[5]:,}<br>"
                "Confidence Review Required: %{customdata[6]:,}<br>"
                "<br>Recommended Action:<br>"
                "%{customdata[7]}"
                "<extra></extra>"
            ),
            showlegend=False
        )
    )

    maximum_count = int(
        distribution["building_count"].max()
    )

    axis_maximum = max(
        1.5,
        maximum_count * 1.30
    )

    fig.update_layout(
        height=400,
        hovermode="closest",
        bargap=0.35,
        showlegend=False,
        margin={
            "l": 20,
            "r": 35,
            "t": 30,
            "b": 60
        },
        meta={
            "total_buildings": total,
            "scored_buildings": scored,
            "unscored_buildings": total - scored,
            "priority_inspection_buildings": priority_count,
            "category_count": len(distribution),
            "complete_assessments": int(
                distribution["complete_assessments"].sum()
            ),
            "partial_assessments": int(
                distribution["partial_assessments"].sum()
            ),
            "portfolio_share_total_pct": float(
                distribution["portfolio_share_pct"].sum()
            ),
            "priority_counts": {
                str(row.inspection_priority): int(
                    row.building_count
                )
                for row in distribution.itertuples(index=False)
            }
        }
    )

    fig.update_xaxes(
        title_text="Number of Buildings",
        range=[0, axis_maximum],
        rangemode="tozero",
        tickformat=",d",
        zeroline=False
    )

    if maximum_count <= 10:
        fig.update_xaxes(
            tickmode="linear",
            tick0=0,
            dtick=1
        )

    fig.update_yaxes(
        title_text=None,
        categoryorder="array",
        categoryarray=list(PRIORITY_LEVELS)[::-1],
        showgrid=False,
        zeroline=False
    )

    fig.update_layout(
        margin=dict(l=160, r=35, t=30, b=60)
    )

    fig.update_yaxes(
        automargin=True,
        ticklabelposition="outside"
    )

    return apply_chart_style(fig)
