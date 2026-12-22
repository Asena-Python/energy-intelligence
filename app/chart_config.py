"""Centralized Plotly configuration for Energy Intelligence."""

# Shared interactive chart configuration
PLOTLY_CONFIG = {
    "displaylogo": False,
    "scrollZoom": True,
    "responsive": True,
    "displayModeBar": True,
    "doubleClick": "reset",
    "showTips": True,
    "toImageButtonOptions": {
        "format": "png",
        "filename": "energy_intelligence_chart",
        "scale": 2,
    },
}

# Shared visual theme
CHART_BACKGROUND = "#172233"
CHART_TEXT_COLOR = "#F1F5F9"
CHART_GRID_COLOR = "rgba(148,163,184,0.12)"

# Shared energy series colors
ACTUAL_COLOR = "#38D9A9"
PREDICTED_COLOR = "#60A5FA"
REFERENCE_COLOR = "#EAB308"

# Shared anomaly severity colors
SEVERITY_COLORS = {
    "Normal": "#22C55E",
    "Warning": "#EAB308",
    "High": "#F97316",
    "Critical": "#EF4444",
}

# Shared hover label styling
HOVER_STYLE = {
    "bgcolor": "#0D1420",
    "bordercolor": "#64748B",
    "font": {
        "color": "#F1F5F9",
        "size": 13,
    },
    "align": "left",
    "namelength": -1,
}


def apply_chart_style(fig):
    """Apply shared visual styling without changing chart data."""

    fig.update_layout(
        paper_bgcolor=CHART_BACKGROUND,
        plot_bgcolor=CHART_BACKGROUND,
        font_color=CHART_TEXT_COLOR,
        hoverlabel=HOVER_STYLE,
    )

    fig.update_traces(
        hoverlabel=HOVER_STYLE
    )

    fig.update_xaxes(
        gridcolor=CHART_GRID_COLOR
    )

    fig.update_yaxes(
        gridcolor=CHART_GRID_COLOR
    )

    return fig
