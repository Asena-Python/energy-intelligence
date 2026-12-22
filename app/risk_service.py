"""
Energy Intelligence
Building Risk Assessment Service
"""

import pandas as pd

from app.data_loader import load_risk_inventory


# ============================================================
# RISK CLASSIFICATION
# ============================================================

PRIORITY_LEVELS = [
    "Critical",
    "High",
    "Moderate",
    "Low",
    "Insufficient Data",
    "Not Evaluated"
]

PRIORITY_COLORS = {
    "Critical": "#EF4444",
    "High": "#F97316",
    "Moderate": "#EAB308",
    "Low": "#22C55E",
    "Insufficient Data": "#94A3B8",
    "Not Evaluated": "#94A3B8"
}


# ============================================================
# FILTERED RISK INVENTORY
# ============================================================

def get_filtered_risk_inventory(building_ids=None):

    inventory = load_risk_inventory().copy()

    if building_ids is not None:

        inventory = inventory.loc[
            inventory["building_id"].isin(building_ids)
        ].copy()

    return (
        inventory
        .sort_values(
            "composite_risk_score",
            ascending=False,
            na_position="last"
        )
        .reset_index(drop=True)
    )


# ============================================================
# RISK KPI CALCULATION
# ============================================================

def calculate_risk_kpis(inventory):

    total_buildings = len(inventory)

    scored = inventory.loc[
        inventory["composite_risk_score"].notna()
    ]

    scored_buildings = len(scored)

    unscored_buildings = (
        total_buildings - scored_buildings
    )

    priority_counts = {
        level: int(
            inventory["inspection_priority"]
            .eq(level).sum()
        )
        for level in PRIORITY_LEVELS
    }

    return {
        "total_buildings": total_buildings,

        "scored_buildings": scored_buildings,

        "unscored_buildings": unscored_buildings,

        "assessment_coverage_pct": (
            scored_buildings / total_buildings * 100
            if total_buildings > 0 else None
        ),

        "mean_risk_score": (
            float(scored["composite_risk_score"].mean())
            if scored_buildings > 0 else None
        ),

        "maximum_risk_score": (
            float(scored["composite_risk_score"].max())
            if scored_buildings > 0 else None
        ),

        "critical_buildings":
            priority_counts["Critical"],

        "high_risk_buildings":
            priority_counts["High"],

        "priority_inspection_buildings": (
            priority_counts["Critical"]
            + priority_counts["High"]
        ),

        "priority_counts": priority_counts
    }


# ============================================================
# INSPECTION PRIORITY RANKING
# ============================================================

def get_inspection_ranking(inventory):

    ranked = inventory.loc[
        inventory["composite_risk_score"].notna()
    ].copy()

    return (
        ranked
        .sort_values(
            ["composite_risk_score", "building_id"],
            ascending=[False, True]
        )
        .reset_index(drop=True)
    )


# ============================================================
# BUILDING RISK DETAILS
# ============================================================

def get_building_risk_details(building_id):

    inventory = load_risk_inventory()

    building = inventory.loc[
        inventory["building_id"].eq(building_id)
    ]

    if building.empty:
        raise ValueError(
            f"Building not found: {building_id}"
        )

    return building.iloc[0].to_dict()


# ============================================================
# SELECTED BUILDING INSPECTION RANKING
# ============================================================

def get_selected_inspection_ranking(inventory):
    """Rank scored buildings within the selected portfolio."""

    required_columns = [
        "building_id",
        "global_risk_rank",
        "composite_risk_score",
        "inspection_priority",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in inventory.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing ranking columns: {missing_columns}"
        )

    if inventory["building_id"].isna().any():
        raise ValueError("Missing building IDs detected.")

    if inventory["building_id"].duplicated().any():
        raise ValueError("Duplicate building IDs detected.")

    ranking = get_inspection_ranking(inventory)

    if not ranking["composite_risk_score"].between(0, 100).all():
        raise ValueError("Invalid composite risk scores.")

    if ranking["global_risk_rank"].isna().any():
        raise ValueError("Missing global risk ranks.")

    if ranking["global_risk_rank"].duplicated().any():
        raise ValueError("Duplicate global risk ranks.")

    # Recalculate selection-specific ranks when necessary.
    ranking = ranking.drop(
        columns=["selected_risk_rank"],
        errors="ignore"
    )

    ranking.insert(
        0,
        "selected_risk_rank",
        range(1, len(ranking) + 1)
    )

    return ranking
