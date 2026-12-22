"""Interactive visualizations for portfolio energy risk drivers."""

import pandas as pd
import plotly.graph_objects as go

from app.chart_config import apply_chart_style

from app.risk_driver_service import (
    RISK_GROUPS,
    RISK_GROUP_COLORS,
    calculate_primary_driver_distribution,
    calculate_indicator_contribution_summary,
    calculate_dominant_risk_distribution,
)


def _format_optional(value, decimals=2):
    """Format available numeric values without hiding missing data."""

    if pd.isna(value):
        return "N/A"

    return f"{value:,.{decimals}f}"


def _require_scored_buildings(count):
    """Prevent misleading charts for unscored portfolios."""

    if count == 0:
        raise ValueError(
            "No scored buildings available for risk driver visualization."
        )


def _add_group_legend(fig):
    """Add consistent structural and operational legend entries."""

    for group in RISK_GROUPS:

        fig.add_trace(
            go.Bar(
                x=[None],
                y=[None],
                orientation="h",
                name=group,
                marker_color=RISK_GROUP_COLORS[group],
                hoverinfo="skip",
                showlegend=True,
            )
        )

    return fig


def create_primary_driver_distribution_chart(inventory):
    """Visualize the frequency of primary energy risk drivers."""

    distribution = calculate_primary_driver_distribution(
        inventory
    )

    scored_count = int(
        distribution["building_count"].sum()
    )

    _require_scored_buildings(scored_count)

    labels = [
        f"{count:,} ({share:.1f}%)"
        for count, share in zip(
            distribution["building_count"],
            distribution["scored_share_pct"],
        )
    ]

    customdata = [
        [
            row["risk_driver"],
            row["risk_group"],
            float(row["scored_share_pct"]),
            float(row["portfolio_share_pct"]),
            int(row["priority_inspection_buildings"]),
            _format_optional(
                row["mean_primary_contribution"]
            ),
            _format_optional(
                row["mean_composite_risk_score"]
            ),
        ]
        for _, row in distribution.iterrows()
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=distribution["building_count"],
            y=distribution["short_label"],
            orientation="h",
            name="Buildings",
            marker=dict(
                color=distribution["color"],
                line=dict(
                    color="#172233",
                    width=1,
                ),
            ),
            text=labels,
            textposition="outside",
            cliponaxis=False,
            customdata=customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Risk Group: %{customdata[1]}<br>"
                "Buildings: %{x:,d}<br>"
                "Share of Scored Buildings: "
                "%{customdata[2]:.2f}%<br>"
                "Share of Total Portfolio: "
                "%{customdata[3]:.2f}%<br>"
                "Priority Inspections: %{customdata[4]}<br>"
                "Mean Primary Contribution: "
                "%{customdata[5]} points<br>"
                "Mean Composite Risk Score: "
                "%{customdata[6]}"
                "<extra></extra>"
            ),
            showlegend=False,
        )
    )

    _add_group_legend(fig)

    maximum_count = int(
        distribution["building_count"].max()
    )

    fig.update_layout(
        height=440,
        bargap=0.35,
        hovermode="closest",
        margin=dict(
            l=180,
            r=45,
            t=30,
            b=100,
        ),
        legend=dict(
            orientation="h",
            x=0,
            y=-0.22,
            itemclick=False,
            itemdoubleclick=False,
        ),
        meta={
            "total_buildings": len(inventory),
            "scored_buildings": scored_count,
            "unscored_buildings": (
                len(inventory) - scored_count
            ),
            "indicator_count": len(distribution),
            "primary_driver_counts": {
                row["risk_driver"]: int(
                    row["building_count"]
                )
                for _, row in distribution.iterrows()
            },
        },
    )

    fig.update_xaxes(
        title="Number of Buildings",
        range=[0, max(1.5, maximum_count * 1.35)],
        tickformat=",d",
        rangemode="tozero",
        zeroline=False,
    )

    if maximum_count <= 10:
        fig.update_xaxes(
            dtick=1,
            tick0=0,
        )

    fig.update_yaxes(
        categoryorder="array",
        categoryarray=(
            distribution["short_label"]
            .tolist()[::-1]
        ),
        showgrid=False,
        automargin=True,
        ticklabelposition="outside",
    )

    return apply_chart_style(fig)


def create_indicator_contribution_chart(inventory):
    """Visualize each indicator's share of total portfolio risk points."""

    summary = calculate_indicator_contribution_summary(
        inventory
    )

    scored_count = int(
        summary["scored_buildings"].iloc[0]
    )

    _require_scored_buildings(scored_count)

    labels = [
        f"{value:.2f}%"
        if pd.notna(value)
        else "N/A"
        for value in summary[
            "portfolio_contribution_share_pct"
        ]
    ]

    customdata = [
        [
            row["risk_driver"],
            row["risk_group"],
            _format_optional(
                row["total_contribution"]
            ),
            _format_optional(
                row["mean_contribution_per_scored_building"]
            ),
            _format_optional(
                row["mean_contribution_available"]
            ),
            int(row["available_buildings"]),
            int(row["missing_buildings"]),
            int(row["positive_contribution_buildings"]),
            _format_optional(row["coverage_pct"]),
            float(row["base_weight_pct"]),
        ]
        for _, row in summary.iterrows()
    ]

    values = [
        None if pd.isna(value) else float(value)
        for value in summary[
            "portfolio_contribution_share_pct"
        ]
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=values,
            y=summary["short_label"],
            orientation="h",
            name="Risk Contribution",
            marker=dict(
                color=summary["color"],
                line=dict(
                    color="#172233",
                    width=1,
                ),
            ),
            text=labels,
            textposition="outside",
            cliponaxis=False,
            customdata=customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Risk Group: %{customdata[1]}<br>"
                "Portfolio Risk Share: %{x:.2f}%<br>"
                "Total Contribution: "
                "%{customdata[2]} points<br>"
                "Mean per Scored Building: "
                "%{customdata[3]} points<br>"
                "Mean per Available Building: "
                "%{customdata[4]} points<br>"
                "Available Buildings: %{customdata[5]}<br>"
                "Missing Buildings: %{customdata[6]}<br>"
                "Positive Contributions: %{customdata[7]}<br>"
                "Indicator Coverage: %{customdata[8]}%<br>"
                "Base Weight: %{customdata[9]:.1f}%"
                "<extra></extra>"
            ),
            showlegend=False,
        )
    )

    _add_group_legend(fig)

    maximum_share = max(
        value for value in values
        if value is not None
    )

    fig.update_layout(
        height=440,
        bargap=0.35,
        hovermode="closest",
        margin=dict(
            l=180,
            r=45,
            t=30,
            b=100,
        ),
        legend=dict(
            orientation="h",
            x=0,
            y=-0.22,
            itemclick=False,
            itemdoubleclick=False,
        ),
        meta={
            "total_buildings": len(inventory),
            "scored_buildings": scored_count,
            "unscored_buildings": (
                len(inventory) - scored_count
            ),
            "indicator_count": len(summary),
            "total_risk_points": float(
                summary["total_contribution"].sum()
            ),
            "total_contribution_share_pct": float(
                summary[
                    "portfolio_contribution_share_pct"
                ].sum()
            ),
            "unavailable_indicators": (
                summary.loc[
                    summary["available_buildings"].eq(0),
                    "risk_driver",
                ].tolist()
            ),
        },
    )

    fig.update_xaxes(
        title="Share of Total Portfolio Risk Points (%)",
        range=[0, max(5, maximum_share * 1.30)],
        ticksuffix="%",
        rangemode="tozero",
        zeroline=False,
    )

    fig.update_yaxes(
        categoryorder="array",
        categoryarray=(
            summary["short_label"]
            .tolist()[::-1]
        ),
        showgrid=False,
        automargin=True,
        ticklabelposition="outside",
    )

    return apply_chart_style(fig)


def create_dominant_risk_distribution_chart(inventory):
    """Visualize the dominant risk group across scored buildings."""

    distribution = calculate_dominant_risk_distribution(
        inventory
    )

    scored_count = int(
        distribution["building_count"].sum()
    )

    _require_scored_buildings(scored_count)

    visible = distribution.loc[
        distribution["building_count"].gt(0)
    ].copy()

    customdata = [
        [
            float(row["scored_share_pct"]),
            float(row["portfolio_share_pct"]),
            int(row["priority_inspection_buildings"]),
            _format_optional(
                row["mean_composite_risk_score"]
            ),
        ]
        for _, row in visible.iterrows()
    ]

    fig = go.Figure(
        go.Pie(
            labels=visible["risk_group"],
            values=visible["building_count"],
            hole=0.68,
            sort=False,
            direction="clockwise",
            marker=dict(
                colors=visible["color"],
                line=dict(
                    color="#172233",
                    width=2,
                ),
            ),
            textinfo="percent",
            texttemplate="%{percent:.1%}",
            textposition="inside",
            insidetextfont=dict(
                size=15,
                color="#0D1420",
            ),
            customdata=customdata,
            hovertemplate=(
                "<b>%{label}</b><br>"
                "Buildings: %{value:,d}<br>"
                "Share of Scored Buildings: "
                "%{customdata[0]:.2f}%<br>"
                "Share of Total Portfolio: "
                "%{customdata[1]:.2f}%<br>"
                "Priority Inspections: %{customdata[2]}<br>"
                "Mean Composite Risk Score: "
                "%{customdata[3]}"
                "<extra></extra>"
            ),
            showlegend=True,
        )
    )

    fig.add_annotation(
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        text=(
            f"<b>{scored_count:,}</b>"
            "<br>Scored Buildings"
        ),
        showarrow=False,
        font=dict(
            size=17,
            color="#F1F5F9",
        ),
        align="center",
    )

    fig.update_layout(
        height=400,
        margin=dict(
            l=20,
            r=20,
            t=30,
            b=90,
        ),
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=-0.12,
            itemclick=False,
            itemdoubleclick=False,
        ),
        meta={
            "total_buildings": len(inventory),
            "scored_buildings": scored_count,
            "unscored_buildings": (
                len(inventory) - scored_count
            ),
            "dominant_group_counts": {
                row["risk_group"]: int(
                    row["building_count"]
                )
                for _, row in distribution.iterrows()
            },
        },
    )

    return apply_chart_style(fig)


def _create_building_driver_chart(
    inventory, building_id, percentage=False
):
    """Visualize indicator contributions for one scored building."""

    from app.risk_driver_service import (
        get_building_driver_breakdown,
    )

    breakdown = get_building_driver_breakdown(
        inventory, building_id
    )

    selected = inventory.loc[
        inventory["building_id"].eq(building_id)
    ].iloc[0]

    score = selected["composite_risk_score"]

    if pd.isna(score):
        raise ValueError(
            "No risk score available for the selected building."
        )

    value_column = (
        "contribution_share_pct"
        if percentage
        else "risk_contribution"
    )

    suffix = "%" if percentage else " pts"

    values = [
        None if pd.isna(value) else float(value)
        for value in breakdown[value_column]
    ]

    labels = [
        "N/A" if value is None
        else f"{value:.2f}{suffix}"
        for value in values
    ]

    customdata = [
        [
            row["risk_driver"],
            row["risk_group"],
            _format_optional(row["raw_value"]),
            row["unit"],
            _format_optional(row["normalized_score"]),
            _format_optional(row["base_weight_pct"]),
            _format_optional(row["effective_weight_pct"]),
            _format_optional(row["risk_contribution"]),
            _format_optional(row["contribution_share_pct"]),
            (
                str(int(row["driver_rank"]))
                if pd.notna(row["driver_rank"])
                else "Not in Top 3"
            ),
            row["indicator_status"],
        ]
        for _, row in breakdown.iterrows()
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=values,
            y=breakdown["short_label"],
            orientation="h",
            marker=dict(
                color=breakdown["color"],
                line=dict(
                    color="#172233",
                    width=1,
                ),
            ),
            text=labels,
            textposition="outside",
            cliponaxis=False,
            customdata=customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Risk Group: %{customdata[1]}<br>"
                "Raw Indicator: %{customdata[2]} "
                "%{customdata[3]}<br>"
                "Normalized Score: %{customdata[4]}<br>"
                "Base Weight: %{customdata[5]}%<br>"
                "Effective Weight: %{customdata[6]}%<br>"
                "Risk Contribution: %{customdata[7]} points<br>"
                "Contribution Share: %{customdata[8]}%<br>"
                "Driver Rank: %{customdata[9]}<br>"
                "Indicator Status: %{customdata[10]}"
                "<extra></extra>"
            ),
            showlegend=False,
        )
    )

    _add_group_legend(fig)

    # Explicitly display missing indicators without
    # representing them as zero-risk contributions.
    for _, row in breakdown.iterrows():

        if pd.isna(row[value_column]):

            fig.add_annotation(
                x=0,
                y=row["short_label"],
                text="N/A - Missing Indicator",
                showarrow=False,
                xanchor="left",
                xshift=5,
                font=dict(
                    color="#94A3B8",
                    size=11,
                ),
            )

    maximum = max(
        value for value in values
        if value is not None
    )

    fig.update_layout(
        height=440,
        bargap=0.35,
        hovermode="closest",
        margin=dict(
            l=180,
            r=45,
            t=30,
            b=100,
        ),
        legend=dict(
            orientation="h",
            x=0,
            y=-0.22,
            itemclick=False,
            itemdoubleclick=False,
        ),
        meta={
            "building_id": building_id,
            "composite_risk_score": float(score),
            "inspection_priority": selected[
                "inspection_priority"
            ],
            "primary_risk_driver": selected[
                "primary_risk_driver"
            ],
            "dominant_risk_group": selected[
                "dominant_risk_group"
            ],
            "indicator_count": len(breakdown),
            "available_indicators": int(
                breakdown["risk_contribution"]
                .notna().sum()
            ),
            "missing_indicators": int(
                breakdown["risk_contribution"]
                .isna().sum()
            ),
            "total_risk_contribution": float(
                breakdown["risk_contribution"].sum()
            ),
            "total_contribution_share_pct": float(
                breakdown["contribution_share_pct"].sum()
            ),
            "display_mode": (
                "percentage" if percentage else "points"
            ),
        },
    )

    fig.update_xaxes(
        title=(
            "Share of Building Risk Score (%)"
            if percentage
            else "Risk Contribution (Points)"
        ),
        range=[0, max(1, maximum * 1.35)],
        ticksuffix="%" if percentage else "",
        rangemode="tozero",
        zeroline=False,
    )

    fig.update_yaxes(
        categoryorder="array",
        categoryarray=(
            breakdown["short_label"].tolist()[::-1]
        ),
        showgrid=False,
        automargin=True,
        ticklabelposition="outside",
    )

    return apply_chart_style(fig)


def create_building_risk_contribution_chart(
    inventory, building_id
):
    """Display building risk contributions in score points."""

    return _create_building_driver_chart(
        inventory,
        building_id,
        percentage=False,
    )


def create_building_risk_share_chart(
    inventory, building_id
):
    """Display each indicator's share of building risk."""

    return _create_building_driver_chart(
        inventory,
        building_id,
        percentage=True,
    )
