"""Inspection priority classification analytics."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.risk_service import (
    PRIORITY_LEVELS,
    PRIORITY_COLORS,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METHODOLOGY_PATH = (
    PROJECT_ROOT
    / "reports"
    / "risk_scoring"
    / "final_risk_methodology.json"
)

SCORED_PRIORITIES = (
    "Critical",
    "High",
    "Moderate",
    "Low",
)

UNSCORED_PRIORITIES = (
    "Insufficient Data",
    "Not Evaluated",
)

REQUIRED_COLUMNS = (
    "building_id",
    "inspection_priority",
    "composite_risk_score",
    "risk_assessment_status",
    "priority_inspection_flag",
    "data_review_required",
    "confidence_review_required",
)


def load_classification_config():
    """Load and validate the fitted classification configuration."""

    if not METHODOLOGY_PATH.is_file():
        raise FileNotFoundError(
            f"Risk methodology not found: {METHODOLOGY_PATH}"
        )

    with METHODOLOGY_PATH.open(encoding="utf-8") as file:
        methodology = json.load(file)

    config = methodology["configurations"]["classification"]
    thresholds = config["thresholds"]

    moderate = float(thresholds["moderate_threshold"])
    high = float(thresholds["high_threshold"])
    critical = float(thresholds["critical_threshold"])

    if not np.isfinite([moderate, high, critical]).all():
        raise ValueError("Non-finite classification thresholds.")

    if not 0 < moderate < high < critical <= 100:
        raise ValueError("Invalid classification threshold order.")

    if list(config["priority_levels"]) != list(PRIORITY_LEVELS):
        raise ValueError("Inconsistent inspection priority levels.")

    if set(config["priority_actions"]) != set(PRIORITY_LEVELS):
        raise ValueError("Incomplete priority action configuration.")

    if set(config["priority_inspection_classes"]) != {
        "Critical", "High"
    }:
        raise ValueError("Invalid priority inspection classes.")

    if set(config["unscored_classes"]) != set(UNSCORED_PRIORITIES):
        raise ValueError("Invalid unscored priority classes.")

    if config["validated_safety_thresholds"] is not False:
        raise ValueError("Unexpected safety threshold policy.")

    if config["confirmed_equipment_failure"] is not False:
        raise ValueError("Unexpected equipment failure policy.")

    if config["relative_inspection_priority"] is not True:
        raise ValueError("Invalid relative priority policy.")

    if config["threshold_boundary_policy"] != (
        "Inclusive lower bound for each priority class"
    ):
        raise ValueError("Unsupported threshold boundary policy.")

    if config["threshold_reuse_policy"] != (
        "Reuse fitted thresholds until explicit recalibration"
    ):
        raise ValueError("Unsupported threshold reuse policy.")

    return config


def validate_priority_inventory(inventory):
    """Validate inspection priority inventory without modifying it."""

    missing = set(REQUIRED_COLUMNS) - set(inventory.columns)

    if missing:
        raise ValueError(
            f"Missing priority columns: {sorted(missing)}"
        )

    if inventory["building_id"].isna().any():
        raise ValueError("Missing building IDs.")

    if inventory["building_id"].duplicated().any():
        raise ValueError("Duplicate building IDs.")

    if not inventory["inspection_priority"].isin(
        PRIORITY_LEVELS
    ).all():
        raise ValueError("Invalid inspection priority category.")

    scores = inventory["composite_risk_score"]

    if not pd.api.types.is_numeric_dtype(scores):
        raise ValueError("Risk scores must be numeric.")

    scored_mask = scores.notna()

    valid_scores = scores.loc[scored_mask]

    if not np.isfinite(valid_scores).all():
        raise ValueError("Non-finite risk scores.")

    if not valid_scores.between(0, 100).all():
        raise ValueError("Risk scores outside the 0-100 range.")

    scored = inventory.loc[scored_mask]
    unscored = inventory.loc[~scored_mask]

    if not scored["inspection_priority"].isin(
        SCORED_PRIORITIES
    ).all():
        raise ValueError("Invalid scored building classification.")

    if not unscored["inspection_priority"].isin(
        UNSCORED_PRIORITIES
    ).all():
        raise ValueError("Invalid unscored building classification.")

    if not scored["risk_assessment_status"].isin(
        ["Complete Assessment", "Partial Assessment"]
    ).all():
        raise ValueError("Invalid scored assessment status.")

    if not unscored["inspection_priority"].eq(
        unscored["risk_assessment_status"]
    ).all():
        raise ValueError("Inconsistent unscored assessment status.")

    for column in (
        "priority_inspection_flag",
        "data_review_required",
        "confidence_review_required",
    ):

        if not pd.api.types.is_bool_dtype(inventory[column]):
            raise ValueError(f"{column} must be boolean.")

        if inventory[column].isna().any():
            raise ValueError(f"Missing values in {column}.")

    expected_flags = inventory["inspection_priority"].isin(
        ["Critical", "High"]
    )

    if not expected_flags.eq(
        inventory["priority_inspection_flag"]
    ).all():
        raise ValueError("Inconsistent priority inspection flags.")

    if not unscored["data_review_required"].eq(True).all():
        raise ValueError("Unscored buildings require data review.")

    config = load_classification_config()
    thresholds = config["thresholds"]

    expected_priorities = np.select(
        [
            valid_scores >= thresholds["critical_threshold"],
            valid_scores >= thresholds["high_threshold"],
            valid_scores >= thresholds["moderate_threshold"],
        ],
        ["Critical", "High", "Moderate"],
        default="Low",
    )

    if not np.array_equal(
        expected_priorities,
        scored["inspection_priority"].to_numpy()
    ):
        raise ValueError("Classification threshold mismatch.")

    return inventory.copy()


def calculate_priority_distribution(inventory):
    """Calculate category counts and assessment coverage."""

    data = validate_priority_inventory(inventory)
    config = load_classification_config()

    total = len(data)
    scored_total = int(
        data["composite_risk_score"].notna().sum()
    )

    rows = []

    for priority in PRIORITY_LEVELS:

        subset = data.loc[
            data["inspection_priority"].eq(priority)
        ]

        count = len(subset)

        scored_count = int(
            subset["composite_risk_score"].notna().sum()
        )

        complete_count = int(
            subset["risk_assessment_status"]
            .eq("Complete Assessment").sum()
        )

        partial_count = int(
            subset["risk_assessment_status"]
            .eq("Partial Assessment").sum()
        )

        rows.append({
            "inspection_priority": priority,
            "building_count": count,
            "scored_buildings": scored_count,
            "complete_assessments": complete_count,
            "partial_assessments": partial_count,
            "unscored_buildings": count - scored_count,
            "portfolio_share_pct": (
                count / total * 100 if total else None
            ),
            "scored_share_pct": (
                scored_count / scored_total * 100
                if scored_total
                and priority in SCORED_PRIORITIES
                else None
            ),
            "priority_inspection_buildings": int(
                subset["priority_inspection_flag"].sum()
            ),
            "data_review_buildings": int(
                subset["data_review_required"].sum()
            ),
            "confidence_review_buildings": int(
                subset["confidence_review_required"].sum()
            ),
            "priority_color": PRIORITY_COLORS[priority],
            "inspection_action": (
                config["priority_actions"][priority]
            ),
        })

    return pd.DataFrame(rows)


def calculate_priority_summary(inventory):
    """Summarize inspection and assessment priorities."""

    data = validate_priority_inventory(inventory)

    total = len(data)

    scored = int(
        data["composite_risk_score"].notna().sum()
    )

    priority_count = int(
        data["priority_inspection_flag"].sum()
    )

    partial_mask = data["risk_assessment_status"].eq(
        "Partial Assessment"
    )

    priority_partial = int(
        (partial_mask & data["priority_inspection_flag"]).sum()
    )

    return {
        "total_buildings": total,
        "scored_buildings": scored,
        "unscored_buildings": total - scored,
        "complete_assessments": int(
            data["risk_assessment_status"]
            .eq("Complete Assessment").sum()
        ),
        "partial_assessments": int(partial_mask.sum()),
        "priority_inspection_buildings": priority_count,
        "priority_inspection_complete_assessments": (
            priority_count - priority_partial
        ),
        "priority_inspection_partial_assessments": (
            priority_partial
        ),
        "data_review_buildings": int(
            data["data_review_required"].sum()
        ),
        "confidence_review_buildings": int(
            data["confidence_review_required"].sum()
        ),
        "assessment_coverage_pct": (
            scored / total * 100 if total else None
        ),
        "priority_inspection_share_pct": (
            priority_count / total * 100 if total else None
        ),
        "priority_inspection_scored_share_pct": (
            priority_count / scored * 100 if scored else None
        ),
    }


def get_priority_classification_rules():
    """Return fixed classification rules for dashboard display."""

    config = load_classification_config()
    thresholds = config["thresholds"]

    moderate = thresholds["moderate_threshold"]
    high = thresholds["high_threshold"]
    critical = thresholds["critical_threshold"]

    bounds = {
        "Critical": (critical, 100.0, True),
        "High": (high, critical, False),
        "Moderate": (moderate, high, False),
        "Low": (0.0, moderate, False),
        "Insufficient Data": (None, None, None),
        "Not Evaluated": (None, None, None),
    }

    rows = []

    for priority in PRIORITY_LEVELS:

        lower, upper, upper_inclusive = bounds[priority]

        rows.append({
            "inspection_priority": priority,
            "minimum_score": lower,
            "maximum_score": upper,
            "lower_bound_inclusive": (
                True if lower is not None else None
            ),
            "upper_bound_inclusive": upper_inclusive,
            "score_required": priority in SCORED_PRIORITIES,
            "priority_inspection_required": (
                priority in config["priority_inspection_classes"]
            ),
            "priority_color": PRIORITY_COLORS[priority],
            "inspection_action": (
                config["priority_actions"][priority]
            ),
        })

    return pd.DataFrame(rows)
