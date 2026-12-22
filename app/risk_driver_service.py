"""Analytics services for energy risk driver interpretation."""

import numpy as np
import pandas as pd

from app.risk_analytics_service import get_scored_risk_data


RISK_DRIVER_CONFIG = {
    "eda_eui_ratio": {
        "label": "Elevated Energy Intensity",
        "short_label": "Energy Intensity",
        "group": "Structural Energy Performance",
        "base_weight": 0.15,
        "unit": "ratio",
    },
    "eda_base_load_excess_pp": {
        "label": "Excessive Base Load",
        "short_label": "Base Load",
        "group": "Structural Energy Performance",
        "base_weight": 0.15,
        "unit": "percentage points",
    },
    "eda_peak_to_p99_ratio": {
        "label": "Abnormal Demand Peaks",
        "short_label": "Demand Peaks",
        "group": "Structural Energy Performance",
        "base_weight": 0.10,
        "unit": "ratio",
    },
    "anomaly_rate_pct": {
        "label": "Frequent Consumption Anomalies",
        "short_label": "Anomaly Frequency",
        "group": "Operational Anomaly Risk",
        "base_weight": 0.15,
        "unit": "%",
    },
    "critical_rate_pct": {
        "label": "Frequent Critical Anomalies",
        "short_label": "Critical Anomalies",
        "group": "Operational Anomaly Risk",
        "base_weight": 0.20,
        "unit": "%",
    },
    "max_event_duration_hours": {
        "label": "Persistent Anomaly Events",
        "short_label": "Persistent Anomalies",
        "group": "Operational Anomaly Risk",
        "base_weight": 0.15,
        "unit": "hours",
    },
    "absolute_deviation_to_consumption_pct": {
        "label": "High Relative Energy Deviation",
        "short_label": "Energy Deviation",
        "group": "Operational Anomaly Risk",
        "base_weight": 0.10,
        "unit": "%",
    },
}

RISK_GROUPS = (
    "Structural Energy Performance",
    "Operational Anomaly Risk",
)

RISK_GROUP_COLORS = {
    "Structural Energy Performance": "#60A5FA",
    "Operational Anomaly Risk": "#38D9A9",
}

DRIVER_LEVELS = ("primary", "secondary", "tertiary")

TOLERANCE = 1e-6

REQUIRED_DRIVER_COLUMNS = [
    "primary_driver_share_pct",
    "top_3_driver_share_pct",
    "dominant_risk_group",
    "identified_risk_driver_count",
]

for level in DRIVER_LEVELS:
    REQUIRED_DRIVER_COLUMNS.extend([
        f"{level}_risk_driver",
        f"{level}_risk_indicator",
        f"{level}_risk_contribution",
    ])

for indicator in RISK_DRIVER_CONFIG:
    REQUIRED_DRIVER_COLUMNS.extend([
        indicator,
        f"{indicator}_normalized",
        f"{indicator}_effective_weight",
        f"{indicator}_risk_contribution",
    ])


def _percentage(numerator, denominator):
    """Return a percentage or None for an undefined denominator."""
    if denominator == 0:
        return None

    return float(numerator / denominator * 100)


def _optional_float(value):
    """Preserve missing numeric values."""
    return None if pd.isna(value) else float(value)


def get_risk_driver_data(inventory):
    """Return validated scored buildings with risk driver information."""

    missing = [
        column for column in REQUIRED_DRIVER_COLUMNS
        if column not in inventory.columns
    ]

    if missing:
        raise ValueError(
            f"Missing risk driver columns: {missing}"
        )

    scored = get_scored_risk_data(inventory).copy()

    if scored.empty:
        return scored

    if scored["composite_risk_score"].le(0).any():
        raise ValueError(
            "Risk driver analysis requires positive composite scores."
        )

    if scored["primary_risk_driver"].isna().any():
        raise ValueError(
            "Scored buildings must have a primary risk driver."
        )

    if not scored["dominant_risk_group"].isin(RISK_GROUPS).all():
        raise ValueError("Invalid dominant risk group.")

    contribution_columns = [
        f"{indicator}_risk_contribution"
        for indicator in RISK_DRIVER_CONFIG
    ]

    contributions = scored[contribution_columns]

    available_values = contributions.stack().to_numpy(dtype=float)

    if not np.isfinite(available_values).all():
        raise ValueError("Non-finite risk contributions.")

    if (available_values < 0).any():
        raise ValueError("Negative risk contributions.")

    if not np.allclose(
        contributions.sum(axis=1),
        scored["composite_risk_score"],
        atol=TOLERANCE,
        rtol=0,
    ):
        raise ValueError(
            "Indicator contributions do not reconcile with composite scores."
        )

    expected_counts = contributions.gt(0).sum(axis=1)

    if not scored["identified_risk_driver_count"].eq(
        expected_counts
    ).all():
        raise ValueError("Invalid identified risk driver counts.")

    sorted_values = np.sort(
        contributions.fillna(-np.inf).to_numpy(dtype=float),
        axis=1,
    )[:, ::-1]

    for position, level in enumerate(DRIVER_LEVELS):

        indicator_column = f"{level}_risk_indicator"
        label_column = f"{level}_risk_driver"
        value_column = f"{level}_risk_contribution"

        available = scored[indicator_column].notna()

        if not (
            available.equals(scored[label_column].notna())
            and available.equals(scored[value_column].notna())
            and available.equals(expected_counts.gt(position))
        ):
            raise ValueError(
                f"Inconsistent {level} risk driver availability."
            )

        expected_labels = scored.loc[
            available, indicator_column
        ].map({
            key: config["label"]
            for key, config in RISK_DRIVER_CONFIG.items()
        })

        if not scored.loc[
            available, label_column
        ].eq(expected_labels).all():
            raise ValueError(
                f"Invalid {level} risk driver labels."
            )

        actual_values = scored.loc[
            available, value_column
        ].to_numpy(dtype=float)

        expected_values = sorted_values[
            available.to_numpy(), position
        ]

        if not np.allclose(
            actual_values,
            expected_values,
            atol=TOLERANCE,
            rtol=0,
        ):
            raise ValueError(
                f"Invalid {level} risk driver ranking."
            )

        for indicator in RISK_DRIVER_CONFIG:

            mask = scored[indicator_column].eq(indicator)

            if not np.allclose(
                scored.loc[mask, value_column],
                scored.loc[
                    mask, f"{indicator}_risk_contribution"
                ],
                atol=TOLERANCE,
                rtol=0,
            ):
                raise ValueError(
                    f"Inconsistent {level} risk contribution."
                )

    indicator_fields = [
        f"{level}_risk_indicator"
        for level in DRIVER_LEVELS
    ]

    for values in scored[indicator_fields].itertuples(
        index=False, name=None
    ):
        available = [v for v in values if pd.notna(v)]

        if len(available) != len(set(available)):
            raise ValueError("Duplicate ranked risk indicators.")

    expected_primary_share = (
        scored["primary_risk_contribution"]
        / scored["composite_risk_score"] * 100
    )

    expected_top_three_share = (
        scored[
            [
                f"{level}_risk_contribution"
                for level in DRIVER_LEVELS
            ]
        ].sum(axis=1)
        / scored["composite_risk_score"] * 100
    )

    if not np.allclose(
        scored["primary_driver_share_pct"],
        expected_primary_share,
        atol=TOLERANCE,
        rtol=0,
    ):
        raise ValueError("Invalid primary driver share.")

    if not np.allclose(
        scored["top_3_driver_share_pct"],
        expected_top_three_share,
        atol=TOLERANCE,
        rtol=0,
    ):
        raise ValueError("Invalid top three driver share.")

    return scored


def calculate_risk_driver_summary(inventory):
    """Calculate portfolio-level risk driver KPIs."""

    scored = get_risk_driver_data(inventory)

    total = len(inventory)
    scored_count = len(scored)

    summary = {
        "total_buildings": total,
        "scored_buildings": scored_count,
        "unscored_buildings": total - scored_count,
        "assessment_coverage_pct": _percentage(
            scored_count, total
        ),
        "most_common_primary_driver": None,
        "most_common_primary_driver_count": 0,
        "most_common_primary_driver_share_pct": None,
        "mean_primary_driver_share_pct": None,
        "mean_top_3_driver_share_pct": None,
        "mean_identified_driver_count": None,
        "structural_dominant_buildings": 0,
        "operational_dominant_buildings": 0,
    }

    if scored.empty:
        return summary

    counts = (
        scored["primary_risk_driver"]
        .value_counts()
        .rename_axis("driver")
        .reset_index(name="count")
        .sort_values(
            ["count", "driver"],
            ascending=[False, True],
        )
    )

    most_common = counts.iloc[0]

    summary.update({
        "most_common_primary_driver": most_common["driver"],
        "most_common_primary_driver_count": int(
            most_common["count"]
        ),
        "most_common_primary_driver_share_pct": _percentage(
            most_common["count"], scored_count
        ),
        "mean_primary_driver_share_pct": float(
            scored["primary_driver_share_pct"].mean()
        ),
        "mean_top_3_driver_share_pct": float(
            scored["top_3_driver_share_pct"].mean()
        ),
        "mean_identified_driver_count": float(
            scored["identified_risk_driver_count"].mean()
        ),
        "structural_dominant_buildings": int(
            scored["dominant_risk_group"].eq(
                RISK_GROUPS[0]
            ).sum()
        ),
        "operational_dominant_buildings": int(
            scored["dominant_risk_group"].eq(
                RISK_GROUPS[1]
            ).sum()
        ),
    })

    return summary


def calculate_primary_driver_distribution(inventory):
    """Summarize primary risk drivers across scored buildings."""

    scored = get_risk_driver_data(inventory)

    rows = []

    for indicator, config in RISK_DRIVER_CONFIG.items():

        selected = scored.loc[
            scored["primary_risk_indicator"].eq(indicator)
        ]

        count = len(selected)

        rows.append({
            "risk_indicator": indicator,
            "risk_driver": config["label"],
            "short_label": config["short_label"],
            "risk_group": config["group"],
            "building_count": count,
            "scored_share_pct": _percentage(
                count, len(scored)
            ),
            "portfolio_share_pct": _percentage(
                count, len(inventory)
            ),
            "priority_inspection_buildings": int(
                selected["inspection_priority"].isin(
                    ["Critical", "High"]
                ).sum()
            ),
            "mean_primary_contribution": _optional_float(
                selected["primary_risk_contribution"].mean()
            ),
            "mean_composite_risk_score": _optional_float(
                selected["composite_risk_score"].mean()
            ),
            "color": RISK_GROUP_COLORS[config["group"]],
        })

    return (
        pd.DataFrame(rows)
        .sort_values(
            ["building_count", "risk_driver"],
            ascending=[False, True],
        )
        .reset_index(drop=True)
    )


def calculate_indicator_contribution_summary(inventory):
    """Summarize contributions from all seven risk indicators."""

    scored = get_risk_driver_data(inventory)

    total_risk_points = float(
        scored["composite_risk_score"].sum()
    )

    rows = []

    for indicator, config in RISK_DRIVER_CONFIG.items():

        contribution = scored[
            f"{indicator}_risk_contribution"
        ]

        available = contribution.notna()

        available_count = int(available.sum())

        total_contribution = (
            float(contribution.sum())
            if available_count > 0 else None
        )

        rows.append({
            "risk_indicator": indicator,
            "risk_driver": config["label"],
            "short_label": config["short_label"],
            "risk_group": config["group"],
            "base_weight_pct": config["base_weight"] * 100,
            "scored_buildings": len(scored),
            "available_buildings": available_count,
            "missing_buildings": len(scored) - available_count,
            "positive_contribution_buildings": int(
                contribution.gt(0).sum()
            ),
            "coverage_pct": _percentage(
                available_count, len(scored)
            ),
            "mean_contribution_available": _optional_float(
                contribution.mean()
            ),
            "median_contribution_available": _optional_float(
                contribution.median()
            ),
            "maximum_contribution": _optional_float(
                contribution.max()
            ),
            "total_contribution": total_contribution,
            "mean_contribution_per_scored_building": (
                total_contribution / len(scored)
                if total_contribution is not None
                and len(scored) > 0
                else None
            ),
            "portfolio_contribution_share_pct": (
                _percentage(
                    total_contribution, total_risk_points
                )
                if total_contribution is not None
                else None
            ),
            "color": RISK_GROUP_COLORS[config["group"]],
        })

    return (
        pd.DataFrame(rows)
        .sort_values(
            ["total_contribution", "risk_driver"],
            ascending=[False, True],
            na_position="last",
        )
        .reset_index(drop=True)
    )


def calculate_dominant_risk_distribution(inventory):
    """Calculate structural and operational dominance counts."""

    scored = get_risk_driver_data(inventory)

    rows = []

    for group in RISK_GROUPS:

        selected = scored.loc[
            scored["dominant_risk_group"].eq(group)
        ]

        count = len(selected)

        rows.append({
            "risk_group": group,
            "building_count": count,
            "scored_share_pct": _percentage(
                count, len(scored)
            ),
            "portfolio_share_pct": _percentage(
                count, len(inventory)
            ),
            "priority_inspection_buildings": int(
                selected["inspection_priority"].isin(
                    ["Critical", "High"]
                ).sum()
            ),
            "mean_composite_risk_score": _optional_float(
                selected["composite_risk_score"].mean()
            ),
            "color": RISK_GROUP_COLORS[group],
        })

    return pd.DataFrame(rows)


def get_building_driver_breakdown(inventory, building_id):
    """Return indicator-level contributions for a selected building."""

    if not isinstance(building_id, str) or not building_id.strip():
        raise ValueError("A valid building ID is required.")

    if "building_id" not in inventory.columns:
        raise ValueError("Missing building_id column.")

    selected = inventory.loc[
        inventory["building_id"].eq(building_id)
    ].copy()

    if selected.empty:
        raise ValueError(
            f"Building not found: {building_id}"
        )

    if len(selected) != 1:
        raise ValueError(
            f"Duplicate building ID: {building_id}"
        )

    scored = get_risk_driver_data(selected)

    row = selected.iloc[0]

    score = _optional_float(
        row["composite_risk_score"]
    )

    is_scored = not scored.empty

    ranked_indicators = {
        row[f"{level}_risk_indicator"]: position
        for position, level in enumerate(
            DRIVER_LEVELS, start=1
        )
        if is_scored
        and pd.notna(row[f"{level}_risk_indicator"])
    }

    rows = []

    for indicator, config in RISK_DRIVER_CONFIG.items():

        raw_value = _optional_float(row[indicator])

        normalized = _optional_float(
            row[f"{indicator}_normalized"]
        )

        effective_weight = _optional_float(
            row[f"{indicator}_effective_weight"]
        )

        contribution = _optional_float(
            row[f"{indicator}_risk_contribution"]
        )

        if not is_scored:
            status = "Not Scored"
            effective_weight = None
            contribution = None
        elif contribution is None:
            status = "Missing Indicator"
        elif contribution == 0:
            status = "Zero Contribution"
        else:
            status = "Positive Contribution"

        rows.append({
            "building_id": building_id,
            "risk_indicator": indicator,
            "risk_driver": config["label"],
            "short_label": config["short_label"],
            "risk_group": config["group"],
            "raw_value": raw_value,
            "unit": config["unit"],
            "normalized_score": normalized,
            "base_weight_pct": config["base_weight"] * 100,
            "effective_weight_pct": (
                effective_weight * 100
                if effective_weight is not None else None
            ),
            "risk_contribution": contribution,
            "contribution_share_pct": (
                _percentage(contribution, score)
                if contribution is not None
                and score is not None
                else None
            ),
            "driver_rank": ranked_indicators.get(indicator),
            "indicator_status": status,
            "color": RISK_GROUP_COLORS[config["group"]],
        })

    return (
        pd.DataFrame(rows)
        .sort_values(
            ["risk_contribution", "risk_driver"],
            ascending=[False, True],
            na_position="last",
        )
        .reset_index(drop=True)
    )
