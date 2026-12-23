"""Historical data quality and assessment reliability service."""

import numpy as np
import pandas as pd

from app.building_detail_service import (
    get_building_detail_inventory,
)


QUALITY_COLUMNS = [
    "building_id",
    "site_id",
    "primaryspaceusage",
    "electricity_completeness_pct",
    "eda_data_quality_category",
    "test_evaluation_available",
    "test_coverage_pct",
    "risk_scoring_eligible",
    "risk_assessment_status",
    "inspection_priority",
    "composite_risk_score",
    "risk_indicator_coverage_pct",
    "calibration_confidence",
    "critical_threshold_low_support",
    "data_review_required",
    "confidence_review_required",
    "assessment_limitation",
    "peak_power_kw",
    "load_factor_pct",
]


PERCENTAGE_COLUMNS = [
    "electricity_completeness_pct",
    "test_coverage_pct",
    "risk_indicator_coverage_pct",
]


def get_data_quality_inventory(building_ids=None):
    """Return historical quality indicators for selected buildings."""

    inventory = get_building_detail_inventory(
        building_ids=building_ids
    )

    missing = set(QUALITY_COLUMNS) - set(inventory.columns)

    if missing:
        raise ValueError(
            f"Missing quality columns: {sorted(missing)}"
        )

    data = inventory[QUALITY_COLUMNS].copy()

    if data["building_id"].isna().any():
        raise ValueError("Missing building identifiers.")

    if data["building_id"].duplicated().any():
        raise ValueError("Duplicate building identifiers.")

    if building_ids is not None:
        if set(data["building_id"]) != set(building_ids):
            raise ValueError("Data quality building scope mismatch.")

    for column in PERCENTAGE_COLUMNS:

        values = pd.to_numeric(
            data[column],
            errors="raise",
        ).dropna()

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite percentage: {column}"
            )

        if not values.between(0, 100).all():
            raise ValueError(
                f"Invalid percentage range: {column}"
            )

    return data.sort_values(
        ["site_id", "building_id"]
    ).reset_index(drop=True)


def calculate_data_quality_kpis(data):
    """Calculate quality KPIs without replacing missing values."""

    total = len(data)

    completeness = data[
        "electricity_completeness_pct"
    ].dropna()

    evaluated = int(
        data["test_evaluation_available"].eq(True).sum()
    )

    scored = int(
        data["composite_risk_score"].notna().sum()
    )

    data_review = int(
        data["data_review_required"].eq(True).sum()
    )

    confidence_review = int(
        data["confidence_review_required"].eq(True).sum()
    )

    critical_quality = int(
        data["eda_data_quality_category"].eq("Critical").sum()
    )

    return {
        "total_buildings": total,
        "total_sites": int(data["site_id"].nunique()),
        "mean_electricity_completeness_pct": (
            float(completeness.mean())
            if not completeness.empty else None
        ),
        "completeness_available_buildings": len(completeness),
        "critical_quality_buildings": critical_quality,
        "evaluated_buildings": evaluated,
        "not_evaluated_buildings": total - evaluated,
        "evaluation_coverage_pct": (
            evaluated / total * 100 if total else None
        ),
        "risk_scored_buildings": scored,
        "risk_unscored_buildings": total - scored,
        "risk_assessment_coverage_pct": (
            scored / total * 100 if total else None
        ),
        "data_review_buildings": data_review,
        "confidence_review_buildings": confidence_review,
        "assessment_scope": "Historical Data Quality",
    }
