"""
Energy Intelligence
Building Risk Score Analytics Service
"""

import numpy as np
import pandas as pd

from app.risk_service import get_selected_inspection_ranking


# ============================================================
# ANALYTICS CONFIGURATION
# ============================================================

RISK_SCORE_COLUMNS = [
    "composite_risk_score",
    "structural_risk_score",
    "operational_risk_score",
]

RISK_CONTRIBUTION_COLUMNS = [
    "structural_risk_contribution",
    "operational_risk_contribution",
]

RISK_ANALYTICS_COLUMNS = [
    "building_id",
    "site_id",
    "primaryspaceusage",
    "global_risk_rank",
    "inspection_priority",
    *RISK_SCORE_COLUMNS,
    *RISK_CONTRIBUTION_COLUMNS,
]

STRUCTURAL_WEIGHT = 0.40
OPERATIONAL_WEIGHT = 0.60


# ============================================================
# SCORED RISK DATA
# ============================================================

def get_scored_risk_data(inventory):
    """Prepare validated risk data for dashboard analytics."""

    missing_columns = [
        col for col in RISK_ANALYTICS_COLUMNS
        if col not in inventory.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing risk analytics columns: {missing_columns}"
        )

    scored = get_selected_inspection_ranking(inventory)

    for column in RISK_SCORE_COLUMNS:

        values = scored[column]

        if not pd.api.types.is_numeric_dtype(values):
            raise ValueError(
                f"Non-numeric risk scores: {column}"
            )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite risk scores: {column}"
            )

        if not values.between(0, 100).all():
            raise ValueError(
                f"Invalid risk score range: {column}"
            )

    for column in RISK_CONTRIBUTION_COLUMNS:

        values = scored[column]

        if not pd.api.types.is_numeric_dtype(values):
            raise ValueError(
                f"Non-numeric risk contributions: {column}"
            )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite risk contributions: {column}"
            )

    if not np.allclose(
        scored["structural_risk_contribution"],
        scored["structural_risk_score"] * STRUCTURAL_WEIGHT,
        atol=1e-6,
        rtol=0
    ):
        raise ValueError(
            "Inconsistent structural risk contribution."
        )

    if not np.allclose(
        scored["operational_risk_contribution"],
        scored["operational_risk_score"] * OPERATIONAL_WEIGHT,
        atol=1e-6,
        rtol=0
    ):
        raise ValueError(
            "Inconsistent operational risk contribution."
        )

    if not np.allclose(
        scored["composite_risk_score"],
        scored["structural_risk_contribution"]
        + scored["operational_risk_contribution"],
        atol=1e-6,
        rtol=0
    ):
        raise ValueError(
            "Inconsistent composite risk score."
        )

    return scored


# ============================================================
# RISK SCORE SUMMARY
# ============================================================

def calculate_risk_score_summary(inventory):
    """Calculate descriptive statistics for scored buildings."""

    scored = get_scored_risk_data(inventory)

    total_buildings = len(inventory)
    scored_buildings = len(scored)

    summary = {
        "total_buildings": total_buildings,
        "scored_buildings": scored_buildings,
        "unscored_buildings":
            total_buildings - scored_buildings,

        "assessment_coverage_pct": (
            scored_buildings / total_buildings * 100
            if total_buildings else None
        ),

        "mean_risk_score": None,
        "median_risk_score": None,
        "minimum_risk_score": None,
        "maximum_risk_score": None,
        "risk_score_p90": None,
        "risk_score_p95": None,
        "risk_score_std": None,
        "highest_risk_building": None,
    }

    if scored.empty:
        return summary

    values = scored["composite_risk_score"]

    summary.update({
        "mean_risk_score": float(values.mean()),
        "median_risk_score": float(values.median()),
        "minimum_risk_score": float(values.min()),
        "maximum_risk_score": float(values.max()),
        "risk_score_p90": float(values.quantile(0.90)),
        "risk_score_p95": float(values.quantile(0.95)),
        "risk_score_std": (
            float(values.std(ddof=1))
            if len(values) > 1 else None
        ),
        "highest_risk_building":
            str(scored.iloc[0]["building_id"]),
    })

    return summary


# ============================================================
# TOP RISK BUILDINGS
# ============================================================

def get_top_risk_buildings(inventory, limit=20):
    """Return the highest-risk buildings in the selection."""

    if (
        isinstance(limit, bool)
        or not isinstance(limit, (int, np.integer))
        or limit < 1
    ):
        raise ValueError(
            "Ranking limit must be a positive integer."
        )

    scored = get_scored_risk_data(inventory)

    return (
        scored.head(limit)
        .copy()
        .reset_index(drop=True)
    )


# ============================================================
# RISK COMPONENT SUMMARY
# ============================================================

def calculate_risk_component_summary(inventory):
    """Summarize structural and operational risk components."""

    scored = get_scored_risk_data(inventory)

    rows = []

    components = [
        (
            "Structural Risk",
            "structural_risk_score",
            "structural_risk_contribution",
            STRUCTURAL_WEIGHT,
        ),
        (
            "Operational Risk",
            "operational_risk_score",
            "operational_risk_contribution",
            OPERATIONAL_WEIGHT,
        ),
    ]

    for label, score_col, contribution_col, weight in components:

        rows.append({
            "risk_component": label,
            "weight_pct": weight * 100,
            "scored_buildings": len(scored),

            "mean_score": (
                float(scored[score_col].mean())
                if not scored.empty else None
            ),

            "median_score": (
                float(scored[score_col].median())
                if not scored.empty else None
            ),

            "maximum_score": (
                float(scored[score_col].max())
                if not scored.empty else None
            ),

            "mean_contribution": (
                float(scored[contribution_col].mean())
                if not scored.empty else None
            ),

            "maximum_contribution": (
                float(scored[contribution_col].max())
                if not scored.empty else None
            ),
        })

    return pd.DataFrame(rows)
