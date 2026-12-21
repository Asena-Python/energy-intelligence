import plotly.graph_objects as go

from app.anomaly_charts import SEVERITY_COLORS


SEVERITY_ORDER = [
    "Normal",
    "Warning",
    "High",
    "Critical"
]


# ========================================================
# ANOMALY SEVERITY DISTRIBUTION CHART
# ========================================================

def create_severity_distribution_chart(data):
    """Visualize anomaly severity distribution for selected buildings."""

    if "severity" not in data.columns:
        raise ValueError("Missing severity column.")

    if data.empty:
        raise ValueError("No anomaly records available.")

    if data["severity"].isna().any():
        raise ValueError("Missing severity classifications detected.")

    invalid_severities = (
        set(data["severity"].unique())
        - set(SEVERITY_ORDER)
    )

    if invalid_severities:
        raise ValueError(
            f"Unknown severity classifications: "
            f"{sorted(invalid_severities)}"
        )

    # Calculate severity distribution
    severity_counts = (
        data["severity"]
        .value_counts()
        .reindex(SEVERITY_ORDER, fill_value=0)
        .astype(int)
    )

    total_records = int(severity_counts.sum())

    severity_percentages = (
        severity_counts / total_records * 100
    )

    anomaly_records = int(
        severity_counts["High"]
        + severity_counts["Critical"]
    )

    anomaly_rate = (
        anomaly_records / total_records * 100
    )

    colors = [
        SEVERITY_COLORS[severity]
        for severity in SEVERITY_ORDER
    ]

    # ========================================================
    # INTERACTIVE DONUT CHART
    # ========================================================

    fig = go.Figure(
        data=[
            go.Pie(
                labels=SEVERITY_ORDER,
                values=severity_counts.tolist(),
                customdata=severity_percentages.tolist(),
                hole=0.65,
                sort=False,
                direction="clockwise",
                marker=dict(
                    colors=colors,
                    line=dict(
                        color="#172233",
                        width=2
                    )
                ),
                textinfo="percent",
                textposition="inside",
                hovertemplate=(
                    "Severity: %{label}<br>"
                    "Hourly Records: %{value:,}<br>"
                    "Percentage: %{customdata:.2f}%"
                    "<extra></extra>"
                )
            )
        ]
    )

    # Total evaluated hourly records
    fig.add_annotation(
        x=0.5,
        y=0.5,
        text=(
            f"<b>{total_records:,}</b><br>"
            "Hourly Records"
        ),
        showarrow=False,
        font=dict(
            size=18,
            color="#F1F5F9"
        )
    )

    fig.update_layout(
        title="Anomaly Severity Distribution",
        template="plotly_dark",
        paper_bgcolor="#172233",
        plot_bgcolor="#172233",
        font=dict(color="#F1F5F9"),
        height=420,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.05,
            xanchor="center",
            x=0.5
        ),
        margin=dict(
            l=30,
            r=30,
            t=80,
            b=70
        ),
        meta={
            "total_records": total_records,
            "normal_records": int(
                severity_counts["Normal"]
            ),
            "warning_records": int(
                severity_counts["Warning"]
            ),
            "high_records": int(
                severity_counts["High"]
            ),
            "critical_records": int(
                severity_counts["Critical"]
            ),
            "anomaly_records": anomaly_records,
            "anomaly_rate_pct": anomaly_rate
        }
    )

    return fig