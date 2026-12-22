"""
Energy Intelligence
Building Risk Score Visualizations
"""

import numpy as np
import plotly.graph_objects as go

from app.risk_analytics_service import (
    get_scored_risk_data,
)

from app.chart_config import apply_chart_style


# ============================================================
# COMPOSITE RISK SCORE DISTRIBUTION
# ============================================================

def create_risk_score_distribution_chart(inventory):
    """Visualize composite risk score distribution."""

    scored = get_scored_risk_data(inventory)

    if scored.empty:
        raise ValueError(
            "No valid risk scores available for visualization."
        )

    scores = scored["composite_risk_score"]

    mean_score = float(scores.mean())
    median_score = float(scores.median())

    # Fixed five-point intervals across the 0-100 scale.
    bin_edges = np.arange(0, 105, 5)

    counts, edges = np.histogram(
        scores.to_numpy(),
        bins=bin_edges
    )

    centers = (
        edges[:-1] + edges[1:]
    ) / 2

    percentages = counts / len(scores) * 100

    interval_labels = [
        (
            f"{left:.0f} - <{right:.0f}"
            if right < 100
            else f"{left:.0f} - {right:.0f}"
        )
        for left, right in zip(
            edges[:-1],
            edges[1:]
        )
    ]

    custom_data = [
        [label, float(pct)]
        for label, pct in zip(
            interval_labels,
            percentages
        )
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=centers,
            y=counts,
            width=4.5,
            name="Scored Buildings",
            marker={
                "color": "#38D9A9",
                "line": {
                    "color": "#172233",
                    "width": 1
                }
            },
            customdata=custom_data,
            hovertemplate=(
                "Risk Score: %{customdata[0]}<br>"
                "Buildings: %{y:,}<br>"
                "Share: %{customdata[1]:.2f}%"
                "<extra></extra>"
            )
        )
    )

    # Reference lines are descriptive statistics,
    # not inspection priority thresholds.

    if np.isclose(
        mean_score,
        median_score,
        atol=1e-8,
        rtol=0
    ):

        fig.add_vline(
            x=mean_score,
            line_color="#EAB308",
            line_dash="dash",
            line_width=2,
            annotation_text=(
                f"Mean / Median: {mean_score:.2f}"
            ),
            annotation_position="top right"
        )

    else:

        fig.add_vline(
            x=mean_score,
            line_color="#EAB308",
            line_dash="dash",
            line_width=2,
            annotation_text=(
                f"Mean: {mean_score:.2f}"
            ),
            annotation_position="top right"
        )

        fig.add_vline(
            x=median_score,
            line_color="#60A5FA",
            line_dash="dot",
            line_width=2,
            annotation_text=(
                f"Median: {median_score:.2f}"
            ),
            annotation_position="top left"
        )

    fig.update_layout(
        height=420,
        showlegend=False,
        hovermode="closest",
        bargap=0.1,
        margin={
            "l": 65,
            "r": 30,
            "t": 65,
            "b": 60
        },
        meta={
            "total_buildings": int(len(inventory)),
            "scored_buildings": int(len(scored)),
            "unscored_buildings": int(
                len(inventory) - len(scored)
            ),
            "mean_risk_score": mean_score,
            "median_risk_score": median_score,
            "bin_width": 5,
            "bin_count": int(len(counts)),
            "histogram_total": int(counts.sum()),
            "score_minimum": float(scores.min()),
            "score_maximum": float(scores.max())
        }
    )

    fig.update_xaxes(
        title_text="Composite Risk Score",
        range=[0, 100],
        dtick=10,
        zeroline=False
    )

    fig.update_yaxes(
        title_text="Number of Buildings",
        rangemode="tozero",
        tickformat=",d",
        zeroline=False
    )



    # Ensure integer building count ticks.
    if int(counts.max()) <= 10:
        fig.update_yaxes(
            tickmode="linear",
            tick0=0,
            dtick=1
        )

    # Position reference labels above the plotting area.
    for annotation in fig.layout.annotations:

        label = str(annotation.text)

        if "Mean / Median:" in label:
            color = "#EAB308"
            vertical_shift = 10

        elif "Median:" in label:
            color = "#60A5FA"
            vertical_shift = 30

        elif "Mean:" in label:
            color = "#EAB308"
            vertical_shift = 10

        else:
            continue

        annotation.update(
            yref="paper",
            y=1.0,
            yanchor="bottom",
            xanchor="right" if annotation.x >= 85 else "left",
            xshift=-5 if annotation.x >= 85 else 5,
            yshift=vertical_shift,
            showarrow=False,
            font={
                "size": 12,
                "color": color
            },
            bgcolor="#172233",
            borderpad=3
        )

    fig.update_layout(
        margin=dict(
            l=65,
            r=30,
            t=85,
            b=60
        )
    )

    return apply_chart_style(fig)


# ============================================================
# TOP RISK BUILDINGS COMPARISON
# ============================================================

from app.risk_analytics_service import get_top_risk_buildings
from app.risk_service import PRIORITY_COLORS


def create_top_risk_buildings_chart(inventory, max_buildings=20):
    """Compare the highest-risk buildings in the selection."""

    scored = get_scored_risk_data(inventory)

    top = get_top_risk_buildings(
        inventory,
        limit=max_buildings
    )

    if top.empty:
        raise ValueError(
            "No valid risk scores available for comparison."
        )

    display_data = top.copy()

    priority_order = [
        "Critical",
        "High",
        "Moderate",
        "Low",
    ]

    fig = go.Figure()

    for priority in priority_order:

        category_data = display_data.loc[
            display_data["inspection_priority"] == priority
        ].copy()

        if category_data.empty:
            continue

        custom_data = [
            [
                str(row.site_id),
                str(row.primaryspaceusage),
                int(row.selected_risk_rank),
                int(row.global_risk_rank),
                float(row.structural_risk_score),
                float(row.operational_risk_score),
                str(row.inspection_priority),
            ]
            for row in category_data.itertuples(index=False)
        ]

        fig.add_trace(
            go.Bar(
                x=category_data["composite_risk_score"],
                y=category_data["building_id"],
                orientation="h",
                name=priority,
                marker={
                    "color": PRIORITY_COLORS[priority],
                    "line": {
                        "color": "#172233",
                        "width": 1
                    }
                },
                text=[
                    f"{score:.2f}"
                    for score in category_data[
                        "composite_risk_score"
                    ]
                ],
                textposition="outside",
                cliponaxis=False,
                customdata=custom_data,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Site: %{customdata[0]}<br>"
                    "Building Type: %{customdata[1]}<br>"
                    "Selected Rank: %{customdata[2]}<br>"
                    "Global Rank: %{customdata[3]}<br>"
                    "Composite Risk: %{x:.2f}<br>"
                    "Structural Risk: %{customdata[4]:.2f}<br>"
                    "Operational Risk: %{customdata[5]:.2f}<br>"
                    "Inspection Priority: %{customdata[6]}"
                    "<extra></extra>"
                ),
                showlegend=True
            )
        )

    fig.update_layout(
        height=max(
            300,
            min(1900, 150 + 32 * len(display_data))
        ),
        hovermode="closest",
        bargap=0.30,
        barmode="overlay",
        showlegend=True,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
            "traceorder": "normal",
            "itemclick": "toggle",
            "itemdoubleclick": "toggleothers"
        },
        margin={
            "l": 20,
            "r": 65,
            "t": 65,
            "b": 60
        },
        meta={
            "total_buildings": int(len(inventory)),
            "scored_buildings": int(len(scored)),
            "unscored_buildings": int(
                len(inventory) - len(scored)
            ),
            "displayed_buildings": int(len(display_data)),
            "omitted_scored_buildings": int(
                len(scored) - len(display_data)
            ),
            "requested_limit": int(max_buildings),
            "highest_risk_building": str(
                display_data.iloc[0]["building_id"]
            ),
            "maximum_risk_score": float(
                display_data["composite_risk_score"].max()
            )
        }
    )

    fig.update_xaxes(
        title_text="Composite Risk Score",
        range=[0, 100],
        dtick=10,
        zeroline=False
    )

    fig.update_yaxes(
        title_text=None,
        type="category",
        categoryorder="array",
        categoryarray=display_data["building_id"].tolist(),
        autorange="reversed",
        automargin=True,
        showgrid=False
    )

    return apply_chart_style(fig)


# ============================================================
# STRUCTURAL VS. OPERATIONAL RISK COMPOSITION
# ============================================================

from app.risk_analytics_service import (
    calculate_risk_component_summary,
    STRUCTURAL_WEIGHT,
    OPERATIONAL_WEIGHT,
)


def create_risk_composition_chart(inventory, max_buildings=20):
    """Visualize weighted structural and operational risk contributions."""

    top = get_top_risk_buildings(
        inventory,
        limit=max_buildings
    )

    if top.empty:
        raise ValueError(
            "No valid risk scores available for composition analysis."
        )

    scored = get_scored_risk_data(inventory)

    component_summary = calculate_risk_component_summary(
        inventory
    )

    display_data = top.copy()

    structural = display_data[
        "structural_risk_contribution"
    ].to_numpy(dtype=float)

    operational = display_data[
        "operational_risk_contribution"
    ].to_numpy(dtype=float)

    composite = display_data[
        "composite_risk_score"
    ].to_numpy(dtype=float)

    if not np.allclose(
        structural + operational,
        composite,
        atol=1e-6,
        rtol=0
    ):
        raise ValueError(
            "Risk contributions do not match composite scores."
        )

    custom_data = [
        [
            str(row.site_id),
            str(row.primaryspaceusage),
            int(row.selected_risk_rank),
            int(row.global_risk_rank),
            float(row.structural_risk_score),
            float(row.operational_risk_score),
            float(row.composite_risk_score),
            str(row.inspection_priority),
        ]
        for row in display_data.itertuples(index=False)
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=structural,
            y=display_data["building_id"],
            orientation="h",
            name="Structural Contribution",
            marker={
                "color": "#60A5FA",
                "line": {
                    "color": "#172233",
                    "width": 1
                }
            },
            customdata=custom_data,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Site: %{customdata[0]}<br>"
                "Building Type: %{customdata[1]}<br>"
                "Selected Rank: %{customdata[2]}<br>"
                "Global Rank: %{customdata[3]}<br>"
                "Structural Score: %{customdata[4]:.2f}<br>"
                "Structural Weight: 40%<br>"
                "Weighted Contribution: %{x:.2f}<br>"
                "Composite Risk: %{customdata[6]:.2f}<br>"
                "Priority: %{customdata[7]}"
                "<extra></extra>"
            )
        )
    )

    fig.add_trace(
        go.Bar(
            x=operational,
            y=display_data["building_id"],
            orientation="h",
            name="Operational Contribution",
            marker={
                "color": "#38D9A9",
                "line": {
                    "color": "#172233",
                    "width": 1
                }
            },
            customdata=custom_data,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Site: %{customdata[0]}<br>"
                "Building Type: %{customdata[1]}<br>"
                "Selected Rank: %{customdata[2]}<br>"
                "Global Rank: %{customdata[3]}<br>"
                "Operational Score: %{customdata[5]:.2f}<br>"
                "Operational Weight: 60%<br>"
                "Weighted Contribution: %{x:.2f}<br>"
                "Composite Risk: %{customdata[6]:.2f}<br>"
                "Priority: %{customdata[7]}"
                "<extra></extra>"
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=composite,
            y=display_data["building_id"],
            mode="text",
            text=[
                f"{score:.2f}"
                for score in composite
            ],
            textposition="middle right",
            textfont={
                "size": 12,
                "color": "#F1F5F9"
            },
            cliponaxis=False,
            hoverinfo="skip",
            showlegend=False,
            name="Composite Risk Score"
        )
    )

    fig.update_layout(
        barmode="stack",
        bargap=0.30,
        height=max(
            300,
            min(1900, 150 + 32 * len(display_data))
        ),
        hovermode="closest",
        showlegend=True,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
            "traceorder": "normal",
            "itemclick": False,
            "itemdoubleclick": False
        },
        margin={
            "l": 20,
            "r": 65,
            "t": 65,
            "b": 60
        },
        meta={
            "total_buildings": int(len(inventory)),
            "scored_buildings": int(len(scored)),
            "unscored_buildings": int(
                len(inventory) - len(scored)
            ),
            "displayed_buildings": int(len(display_data)),
            "omitted_scored_buildings": int(
                len(scored) - len(display_data)
            ),
            "requested_limit": int(max_buildings),
            "structural_weight_pct": STRUCTURAL_WEIGHT * 100,
            "operational_weight_pct": OPERATIONAL_WEIGHT * 100,
            "mean_structural_score": float(
                component_summary.iloc[0]["mean_score"]
            ),
            "mean_operational_score": float(
                component_summary.iloc[1]["mean_score"]
            ),
            "mean_structural_contribution": float(
                component_summary.iloc[0]["mean_contribution"]
            ),
            "mean_operational_contribution": float(
                component_summary.iloc[1]["mean_contribution"]
            ),
            "mean_composite_risk_score": float(
                scored["composite_risk_score"].mean()
            )
        }
    )

    fig.update_xaxes(
        title_text="Weighted Risk Contribution",
        range=[0, 100],
        dtick=10,
        zeroline=False
    )

    fig.update_yaxes(
        title_text=None,
        type="category",
        categoryorder="array",
        categoryarray=display_data["building_id"].tolist(),
        autorange="reversed",
        automargin=True,
        showgrid=False
    )

    return apply_chart_style(fig)
