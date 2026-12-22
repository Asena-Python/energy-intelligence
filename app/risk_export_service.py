"""Risk assessment and engineering action CSV exports."""

from app.export_service import create_csv_export

from app.risk_service import (
    get_selected_inspection_ranking,
)

from app.risk_driver_service import (
    get_building_driver_breakdown,
)

from app.recommendation_service import (
    get_building_recommendations,
    get_inspection_action_plan,
    get_data_quality_action_plan,
)


RANKING_EXPORT_COLUMNS = [
    "selected_risk_rank",
    "global_risk_rank",
    "site_risk_rank",
    "usage_risk_rank",
    "building_id",
    "site_id",
    "primaryspaceusage",
    "composite_risk_score",
    "structural_risk_score",
    "operational_risk_score",
    "structural_risk_contribution",
    "operational_risk_contribution",
    "risk_percentile",
    "inspection_priority",
    "risk_assessment_status",
    "risk_indicator_coverage_pct",
    "available_risk_weight_pct",
    "eda_data_quality_category",
    "test_coverage_pct",
    "calibration_confidence",
    "critical_threshold_low_support",
    "primary_risk_driver",
    "secondary_risk_driver",
    "tertiary_risk_driver",
    "dominant_risk_group",
    "general_inspection_action",
    "data_review_required",
    "confidence_review_required",
    "assessment_limitation",
]


DRIVER_EXPORT_COLUMNS = [
    "building_id",
    "risk_indicator",
    "risk_driver",
    "risk_group",
    "raw_value",
    "unit",
    "normalized_score",
    "base_weight_pct",
    "effective_weight_pct",
    "risk_contribution",
    "contribution_share_pct",
    "driver_rank",
    "indicator_status",
]


RECOMMENDATION_EXPORT_COLUMNS = [
    "building_id",
    "action_order",
    "action_group",
    "driver_position",
    "risk_indicator",
    "risk_driver",
    "risk_group",
    "risk_contribution",
    "contribution_share_pct",
    "recommendation",
    "inspection_priority",
    "assessment_limitation",
]


ACTION_PLAN_EXPORT_COLUMNS = [
    "action_plan_rank",
    "global_risk_rank",
    "building_id",
    "site_id",
    "primaryspaceusage",
    "composite_risk_score",
    "inspection_priority",
    "risk_assessment_status",
    "primary_risk_driver",
    "secondary_risk_driver",
    "tertiary_risk_driver",
    "general_inspection_action",
    "engineering_recommendations",
    "recommendation_count",
    "driver_recommendation_count",
    "assessment_limitation",
    "confidence_review_required",
]


DATA_QUALITY_EXPORT_COLUMNS = [
    "building_id",
    "site_id",
    "primaryspaceusage",
    "inspection_priority",
    "risk_assessment_status",
    "general_inspection_action",
    "engineering_recommendations",
    "recommendation_count",
    "assessment_limitation",
    "data_review_required",
]


def validate_export_inventory(inventory):
    """Validate the selected historical risk inventory."""

    required = [
        "building_id",
        "site_id",
        "inspection_priority",
    ]

    missing = [
        column for column in required
        if column not in inventory.columns
    ]

    if missing:
        raise ValueError(
            f"Missing inventory columns: {missing}"
        )

    if inventory["building_id"].isna().any():
        raise ValueError("Missing building identifiers.")

    if inventory["building_id"].duplicated().any():
        raise ValueError("Duplicate building identifiers.")


def validate_export_scope(data, inventory):
    """Ensure exported buildings belong to the selected scope."""

    if data.empty:
        return

    if data["building_id"].isna().any():
        raise ValueError("Missing export building identifiers.")

    if not set(data["building_id"]).issubset(
        set(inventory["building_id"])
    ):
        raise ValueError("Risk export scope mismatch.")


def get_export_building(inventory, building_id):
    """Return the selected building inventory record."""

    validate_export_inventory(inventory)

    selected = inventory.loc[
        inventory["building_id"].eq(building_id)
    ]

    if len(selected) != 1:
        raise ValueError(
            "Selected building must exist exactly once."
        )

    return selected.iloc[0]


def create_risk_ranking_export(inventory):
    """Export scored buildings in selected risk rank order."""

    validate_export_inventory(inventory)

    data = get_selected_inspection_ranking(inventory)

    validate_export_scope(data, inventory)

    if data["building_id"].duplicated().any():
        raise ValueError("Duplicate ranked buildings.")

    return create_csv_export(
        data=data,
        export_name="inspection_ranking_historical",
        columns=RANKING_EXPORT_COLUMNS,
    )


def create_risk_driver_export(inventory, building_id):
    """Export all seven building risk indicators."""

    building = get_export_building(
        inventory, building_id
    )

    data = get_building_driver_breakdown(
        inventory, building_id
    )

    validate_export_scope(data, inventory)

    if not data["building_id"].eq(building_id).all():
        raise ValueError("Risk driver building mismatch.")

    if data["risk_indicator"].duplicated().any():
        raise ValueError("Duplicate risk indicators.")

    return create_csv_export(
        data=data,
        export_name="risk_drivers_historical",
        columns=DRIVER_EXPORT_COLUMNS,
        site_id=building["site_id"],
        building_id=building_id,
    )


def create_building_recommendation_export(
    inventory,
    building_id,
):
    """Export building-specific engineering actions."""

    building = get_export_building(
        inventory, building_id
    )

    data = get_building_recommendations(
        inventory, building_id
    )

    validate_export_scope(data, inventory)

    if not data["building_id"].eq(building_id).all():
        raise ValueError("Recommendation building mismatch.")

    if data["action_order"].duplicated().any():
        raise ValueError("Duplicate action order.")

    data = data.sort_values("action_order")

    return create_csv_export(
        data=data,
        export_name="building_recommendations_historical",
        columns=RECOMMENDATION_EXPORT_COLUMNS,
        site_id=building["site_id"],
        building_id=building_id,
    )


def create_inspection_action_plan_export(inventory):
    """Export prioritized engineering inspection plans."""

    validate_export_inventory(inventory)

    data = get_inspection_action_plan(inventory)

    validate_export_scope(data, inventory)

    if data["building_id"].duplicated().any():
        raise ValueError("Duplicate action plan buildings.")

    return create_csv_export(
        data=data,
        export_name="inspection_action_plan_historical",
        columns=ACTION_PLAN_EXPORT_COLUMNS,
    )


def create_data_quality_action_plan_export(inventory):
    """Export buildings requiring data quality review."""

    validate_export_inventory(inventory)

    data = get_data_quality_action_plan(inventory)

    validate_export_scope(data, inventory)

    if data["building_id"].duplicated().any():
        raise ValueError("Duplicate data quality buildings.")

    return create_csv_export(
        data=data,
        export_name="data_quality_action_plan_historical",
        columns=DATA_QUALITY_EXPORT_COLUMNS,
    )
