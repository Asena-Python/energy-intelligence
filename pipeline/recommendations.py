"""Historical engineering recommendations integration."""

import pandas as pd

from pipeline.config import (
    INSPECTION_ACTION_PLAN_PATH,
    DATA_QUALITY_ACTION_PLAN_PATH,
    RISK_ASSESSMENT_SCOPE,
)

from pipeline.input_validation import validate_request

from pipeline.risk_context import (
    validate_risk_inventory,
    to_native_scalar,
)

from src.risk_scoring import (
    load_inspection_action_plan,
    load_data_quality_action_plan,
)


RECOMMENDATIONS_VERSION = "1.0.0"

REQUIRED_INSPECTION_COLUMNS = (
    "building_id",
    "site_id",
    "action_plan_position",
    "inspection_priority",
    "composite_risk_score",
    "engineering_recommendations",
)

REQUIRED_QUALITY_COLUMNS = (
    "building_id",
    "site_id",
    "risk_assessment_status",
    "data_gap_type",
    "missing_risk_indicators",
    "engineering_recommendations",
)


def split_recommendations(value):
    """Convert existing recommendation text into a list."""

    value = to_native_scalar(value)

    if value is None:
        return []

    if not isinstance(value, str):
        raise TypeError(
            "Recommendation text must be a string."
        )

    return list(dict.fromkeys(
        item.strip()
        for item in value.split("|")
        if item.strip()
    ))


def validate_action_plans(
    inventory,
    inspection,
    quality,
):
    """Validate action plan membership and identities."""

    validate_risk_inventory(inventory)

    required_columns = {
        "general_inspection_action",
        "engineering_recommendations",
    }

    if not required_columns.issubset(
        inventory.columns
    ):
        raise ValueError(
            "Missing inventory recommendation columns."
        )

    for name, frame, required in [
        (
            "Inspection",
            inspection,
            REQUIRED_INSPECTION_COLUMNS,
        ),
        (
            "Data quality",
            quality,
            REQUIRED_QUALITY_COLUMNS,
        ),
    ]:

        if not isinstance(frame, pd.DataFrame):
            raise TypeError(
                f"{name} plan must be a DataFrame."
            )

        if not frame.columns.is_unique:
            raise ValueError(
                f"Duplicate {name} plan columns."
            )

        if not set(required).issubset(frame.columns):
            raise ValueError(
                f"Missing {name} plan columns."
            )

        if frame["building_id"].isna().any():
            raise ValueError(
                f"Missing {name} building identity."
            )

        if not frame["building_id"].is_unique:
            raise ValueError(
                f"Duplicate {name} building identity."
            )

        if frame["site_id"].isna().any():
            raise ValueError(
                f"Missing {name} site identity."
            )

        joined = frame.merge(
            inventory[
                ["building_id", "site_id"]
            ],
            on="building_id",
            how="left",
            suffixes=("_plan", "_inventory"),
            validate="one_to_one",
        )

        if not joined["site_id_plan"].eq(
            joined["site_id_inventory"]
        ).fillna(False).all():
            raise ValueError(
                f"{name} plan identity mismatch."
            )

        if not frame[
            "engineering_recommendations"
        ].map(
            lambda value: bool(
                split_recommendations(value)
            )
        ).all():
            raise ValueError(
                f"Empty {name} recommendations."
            )

    expected_inspection = set(
        inventory.loc[
            inventory["inspection_priority"].isin(
                ["High", "Critical"]
            ),
            "building_id",
        ]
    )

    expected_quality = set(
        inventory.loc[
            inventory["composite_risk_score"].isna(),
            "building_id",
        ]
    )

    inspection_ids = set(
        inspection["building_id"]
    )

    quality_ids = set(
        quality["building_id"]
    )

    if inspection_ids != expected_inspection:
        raise ValueError(
            "Inspection plan membership mismatch."
        )

    if quality_ids != expected_quality:
        raise ValueError(
            "Data quality plan membership mismatch."
        )

    if not inspection_ids.isdisjoint(quality_ids):
        raise ValueError(
            "Action plan membership overlaps."
        )

    indexed = inventory.set_index("building_id")

    for row in inspection.itertuples(index=False):

        reference = indexed.loc[row.building_id]

        if (
            row.inspection_priority
            != reference["inspection_priority"]
        ):
            raise ValueError(
                "Inspection priority mismatch."
            )

        if (
            to_native_scalar(row.composite_risk_score)
            != to_native_scalar(
                reference["composite_risk_score"]
            )
        ):
            raise ValueError(
                "Inspection risk score mismatch."
            )

    for row in quality.itertuples(index=False):

        reference = indexed.loc[row.building_id]

        if (
            row.risk_assessment_status
            != reference["risk_assessment_status"]
        ):
            raise ValueError(
                "Data quality assessment mismatch."
            )

    return {
        "inspection_candidates": len(inspection),
        "data_quality_candidates": len(quality),
        "membership_validated": True,
        "identity_validated": True,
    }


def initialize_action_plans(inventory):
    """Load and validate existing historical action plans."""

    inspection = load_inspection_action_plan(
        INSPECTION_ACTION_PLAN_PATH
    )

    quality = load_data_quality_action_plan(
        DATA_QUALITY_ACTION_PLAN_PATH
    )

    validate_action_plans(
        inventory,
        inspection,
        quality,
    )

    return inspection, quality


def get_engineering_recommendations(
    request,
    inventory,
    inspection,
    quality,
):
    """Retrieve existing building-level engineering actions."""

    validate_request(request)

    validate_action_plans(
        inventory,
        inspection,
        quality,
    )

    selected = inventory.loc[
        inventory["building_id"].eq(
            request.building_id
        )
    ]

    if selected.empty:
        raise ValueError(
            "Unknown recommendation building."
        )

    row = selected.iloc[0]

    if row["site_id"] != request.site_id:
        raise ValueError(
            "Recommendation site identity mismatch."
        )

    inspection_row = inspection.loc[
        inspection["building_id"].eq(
            request.building_id
        )
    ]

    quality_row = quality.loc[
        quality["building_id"].eq(
            request.building_id
        )
    ]

    in_inspection_plan = not inspection_row.empty

    in_quality_plan = not quality_row.empty

    general_action = to_native_scalar(
        row["general_inspection_action"]
    )

    inventory_actions = split_recommendations(
        row["engineering_recommendations"]
    )

    inspection_position = None

    data_gap_type = None

    missing_indicators = to_native_scalar(
        row["missing_risk_indicators"]
    )

    if in_inspection_plan:

        plan_row = inspection_row.iloc[0]

        action_category = "Priority Technical Inspection"

        source = "Inspection Action Plan"

        inspection_position = to_native_scalar(
            plan_row["action_plan_position"]
        )

        plan_actions = split_recommendations(
            plan_row["engineering_recommendations"]
        )

    elif in_quality_plan:

        plan_row = quality_row.iloc[0]

        action_category = "Data Quality Review"

        source = "Data Quality Action Plan"

        data_gap_type = to_native_scalar(
            plan_row["data_gap_type"]
        )

        missing_indicators = to_native_scalar(
            plan_row["missing_risk_indicators"]
        )

        plan_actions = split_recommendations(
            plan_row["engineering_recommendations"]
        )

    else:

        action_category = "Routine Engineering Review"

        source = "Historical Risk Inventory"

        plan_actions = []

    actions = list(dict.fromkeys(
        [
            *split_recommendations(general_action),
            *inventory_actions,
            *plan_actions,
        ]
    ))

    return {
        "recommendations_version":
            RECOMMENDATIONS_VERSION,

        "building_id": request.building_id,

        "site_id": request.site_id,

        "assessment_scope": RISK_ASSESSMENT_SCOPE,

        "assessment_status": to_native_scalar(
            row["risk_assessment_status"]
        ),

        "inspection_priority": to_native_scalar(
            row["inspection_priority"]
        ),

        "action_category": action_category,

        "recommendation_source": source,

        "general_inspection_action": general_action,

        "recommended_actions": actions,

        "recommendation_count": len(actions),

        "recommendations_available": bool(actions),

        "action_plan": {
            "in_inspection_action_plan":
                in_inspection_plan,

            "in_data_quality_action_plan":
                in_quality_plan,

            "inspection_action_plan_position":
                inspection_position,

            "data_gap_type": data_gap_type,

            "missing_risk_indicators":
                missing_indicators,
        },

        "review_requirements": {
            "data_review_required":
                to_native_scalar(
                    row["data_review_required"]
                ),

            "confidence_review_required":
                to_native_scalar(
                    row["confidence_review_required"]
                ),

            "assessment_limitation":
                to_native_scalar(
                    row["assessment_limitation"]
                ),
        },

        "methodology": {
            "historical_recommendations": True,
            "date_specific_recommendations": False,
            "risk_score_recalculated": False,
            "new_fault_diagnosis_generated": False,
            "automatic_equipment_control": False,
            "engineering_verification_required": True,
            "energy_savings_estimated": False,
        },

        "limitations": [
            (
                "Recommendations originate from the "
                "existing historical risk assessment."
            ),
            (
                "Recommendations may reflect observations "
                "outside the requested historical window."
            ),
            (
                "Inspection priorities are not confirmed "
                "equipment faults."
            ),
            (
                "Engineering verification is required "
                "before implementing corrective actions."
            ),
        ],
    }
