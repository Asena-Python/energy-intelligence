"""Historical building risk context integration."""

import math

import numpy as np
import pandas as pd

from pipeline.config import (
    RISK_INVENTORY_PATH,
    RISK_ASSESSMENT_SCOPE,
)

from pipeline.input_validation import validate_request

from src.risk_scoring import (
    load_risk_inventory,
    get_module_info,
)


RISK_CONTEXT_VERSION = "1.0.0"

SCORED_STATUSES = (
    "Complete Assessment",
    "Partial Assessment",
)

UNSCORED_STATUSES = (
    "Insufficient Data",
    "Not Evaluated",
)

RISK_INDICATORS = (
    "eda_eui_ratio",
    "eda_base_load_excess_pp",
    "eda_peak_to_p99_ratio",
    "anomaly_rate_pct",
    "critical_rate_pct",
    "max_event_duration_hours",
    "absolute_deviation_to_consumption_pct",
)

REQUIRED_RISK_COLUMNS = (
    "building_id",
    "site_id",
    "primaryspaceusage",
    "risk_assessment_status",
    "composite_risk_score",
    "structural_risk_score",
    "operational_risk_score",
    "global_risk_rank",
    "site_risk_rank",
    "usage_risk_rank",
    "risk_percentile",
    "inspection_priority",
    "inspection_priority_order",
    "priority_inspection_flag",
    "data_review_required",
    "confidence_review_required",
    "available_risk_indicator_count",
    "available_normalized_indicator_count",
    "normalized_indicator_coverage_pct",
    "available_risk_weight_pct",
    "test_coverage_pct",
    "calibration_confidence",
    "critical_threshold_low_support",
    "dominant_risk_group",
    "identified_risk_driver_count",
    "primary_risk_driver",
    "secondary_risk_driver",
    "tertiary_risk_driver",
    "primary_risk_indicator",
    "secondary_risk_indicator",
    "tertiary_risk_indicator",
    "primary_risk_contribution",
    "secondary_risk_contribution",
    "tertiary_risk_contribution",
    "primary_driver_share_pct",
    "top_3_driver_share_pct",
    "assessment_limitation",
    "missing_risk_indicators",
    *RISK_INDICATORS,
)


def to_native_scalar(value):
    """Convert scalar values into JSON-compatible types."""

    if pd.isna(value):
        return None

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if isinstance(value, (int, np.integer)):
        return int(value)

    if isinstance(value, (float, np.floating)):

        result = float(value)

        if not math.isfinite(result):
            raise ValueError(
                "Non-finite risk value detected."
            )

        return result

    if isinstance(value, str):
        return value

    raise TypeError(
        f"Unsupported risk value type: {type(value)}"
    )


def validate_risk_inventory(inventory):
    """Validate the historical risk inventory contract."""

    if not isinstance(inventory, pd.DataFrame):
        raise TypeError(
            "Risk inventory must be a DataFrame."
        )

    if inventory.empty:
        raise ValueError(
            "Risk inventory cannot be empty."
        )

    if not inventory.columns.is_unique:
        raise ValueError(
            "Duplicate risk inventory columns."
        )

    missing = set(REQUIRED_RISK_COLUMNS).difference(
        inventory.columns
    )

    if missing:
        raise ValueError(
            f"Missing risk columns: {sorted(missing)}"
        )

    for column in [
        "building_id",
        "site_id",
        "primaryspaceusage",
    ]:

        if (
            inventory[column].isna().any()
            or inventory[column]
            .astype(str).str.strip().eq("").any()
        ):
            raise ValueError(
                f"Invalid risk identity: {column}"
            )

    if not inventory["building_id"].is_unique:
        raise ValueError(
            "Duplicate building identifiers."
        )

    scored_mask = inventory[
        "composite_risk_score"
    ].notna()

    scored = inventory.loc[scored_mask]

    unscored = inventory.loc[~scored_mask]

    for column in [
        "composite_risk_score",
        "structural_risk_score",
        "operational_risk_score",
    ]:

        values = pd.to_numeric(
            inventory[column],
            errors="raise",
        ).dropna()

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite risk scores: {column}"
            )

        if not values.between(0, 100).all():
            raise ValueError(
                f"Risk scores outside range: {column}"
            )

    if not scored["risk_assessment_status"].isin(
        SCORED_STATUSES
    ).all():
        raise ValueError(
            "Invalid scored assessment status."
        )

    if not unscored["risk_assessment_status"].isin(
        UNSCORED_STATUSES
    ).all():
        raise ValueError(
            "Invalid unscored assessment status."
        )

    if not scored["inspection_priority"].isin(
        ["Low", "Moderate", "High", "Critical"]
    ).all():
        raise ValueError(
            "Invalid scored inspection priority."
        )

    if not unscored["inspection_priority"].eq(
        unscored["risk_assessment_status"]
    ).all():
        raise ValueError(
            "Invalid unscored inspection priority."
        )

    if scored["global_risk_rank"].isna().any():
        raise ValueError(
            "Scored buildings require global ranks."
        )

    if unscored["global_risk_rank"].notna().any():
        raise ValueError(
            "Unscored buildings cannot have global ranks."
        )

    return {
        "total_buildings": len(inventory),
        "total_sites": int(
            inventory["site_id"].nunique()
        ),
        "scored_buildings": len(scored),
        "unscored_buildings": len(unscored),
        "risk_scoring_coverage_pct":
            len(scored) / len(inventory) * 100.0,
    }


def initialize_risk_inventory():
    """Load and validate the existing historical inventory."""

    inventory = load_risk_inventory(
        RISK_INVENTORY_PATH
    )

    validate_risk_inventory(inventory)

    return inventory


def get_historical_risk_context(
    request,
    inventory,
):
    """Retrieve existing risk context without recalculation."""

    validate_request(request)

    validate_risk_inventory(inventory)

    selected = inventory.loc[
        inventory["building_id"].eq(
            request.building_id
        )
    ]

    if selected.empty:
        raise ValueError(
            f"Unknown risk building: {request.building_id}"
        )

    row = selected.iloc[0]

    if row["site_id"] != request.site_id:
        raise ValueError(
            "Risk inventory site identity mismatch."
        )

    def value(column):
        return to_native_scalar(row[column])

    risk_available = (
        value("composite_risk_score") is not None
    )

    drivers = []

    for position in [
        "primary",
        "secondary",
        "tertiary",
    ]:

        driver = value(
            f"{position}_risk_driver"
        )

        if driver is None or not str(driver).strip():
            continue

        drivers.append({
            "position": position,
            "driver": driver,
            "indicator": value(
                f"{position}_risk_indicator"
            ),
            "risk_contribution": value(
                f"{position}_risk_contribution"
            ),
        })

    module_info = get_module_info()

    context = {
        "context_version": RISK_CONTEXT_VERSION,

        "building": {
            "building_id": value("building_id"),
            "site_id": value("site_id"),
            "primaryspaceusage":
                value("primaryspaceusage"),
        },

        "requested_window": {
            "start_date":
                request.start_date.isoformat(),
            "end_date":
                request.end_date.isoformat(),
        },

        "assessment": {
            "scope": RISK_ASSESSMENT_SCOPE,
            "assessment_type":
                module_info["assessment_type"],
            "assessment_status":
                value("risk_assessment_status"),
            "risk_score_available": risk_available,
            "inspection_priority":
                value("inspection_priority"),
            "inspection_priority_order":
                value("inspection_priority_order"),
            "priority_inspection_flag":
                value("priority_inspection_flag"),
        },

        "scores": {
            "composite_risk_score":
                value("composite_risk_score"),
            "structural_risk_score":
                value("structural_risk_score"),
            "operational_risk_score":
                value("operational_risk_score"),
            "score_scale_min": 0,
            "score_scale_max": 100,
        },

        "ranking": {
            "global_risk_rank":
                value("global_risk_rank"),
            "site_risk_rank":
                value("site_risk_rank"),
            "usage_risk_rank":
                value("usage_risk_rank"),
            "risk_percentile":
                value("risk_percentile"),
        },

        "historical_indicators": {
            column: value(column)
            for column in RISK_INDICATORS
        },

        "risk_drivers": {
            "dominant_risk_group":
                value("dominant_risk_group"),
            "identified_risk_driver_count":
                value("identified_risk_driver_count"),
            "primary_driver_share_pct":
                value("primary_driver_share_pct"),
            "top_3_driver_share_pct":
                value("top_3_driver_share_pct"),
            "top_drivers": drivers,
        },

        "assessment_quality": {
            "available_risk_indicator_count":
                value("available_risk_indicator_count"),
            "available_normalized_indicator_count":
                value(
                    "available_normalized_indicator_count"
                ),
            "normalized_indicator_coverage_pct":
                value(
                    "normalized_indicator_coverage_pct"
                ),
            "available_risk_weight_pct":
                value("available_risk_weight_pct"),
            "test_coverage_pct":
                value("test_coverage_pct"),
            "calibration_confidence":
                value("calibration_confidence"),
            "critical_threshold_low_support":
                value("critical_threshold_low_support"),
            "data_review_required":
                value("data_review_required"),
            "confidence_review_required":
                value("confidence_review_required"),
            "assessment_limitation":
                value("assessment_limitation"),
            "missing_risk_indicators":
                value("missing_risk_indicators"),
        },

        "methodology": {
            "risk_module_version":
                module_info["version"],
            "indicator_count":
                int(module_info["indicator_count"]),
            "group_weights": {
                str(key): float(weight)
                for key, weight
                in module_info["group_weights"].items()
            },
            "priority_thresholds": {
                str(key): float(threshold)
                for key, threshold
                in module_info["priority_thresholds"].items()
            },
            "retrospective_assessment": True,
            "date_specific_risk_score": False,
            "risk_score_recalculated": False,
            "may_include_data_outside_requested_window":
                True,
            "validated_failure_probability": False,
            "confirmed_fault_detection": False,
            "energy_savings_estimated": False,
        },

        "limitations": [
            (
                "Risk scores are existing retrospective "
                "engineering assessment results."
            ),
            (
                "Historical risk context is independent "
                "of the requested inference window."
            ),
            (
                "Historical assessment may include "
                "observations after the requested end date."
            ),
            (
                "Risk scores are relative inspection "
                "priorities, not failure probabilities."
            ),
            (
                "Missing risk scores do not indicate "
                "low risk or normal operation."
            ),
        ],
    }

    return context
