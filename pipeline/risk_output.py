"""Structured historical risk and recommendation output."""

import json

from pipeline.config import RISK_ASSESSMENT_SCOPE

from pipeline.input_validation import validate_request

from pipeline.risk_context import (
    initialize_risk_inventory,
    get_historical_risk_context,
)

from pipeline.recommendations import (
    initialize_action_plans,
    get_engineering_recommendations,
)


RISK_OUTPUT_VERSION = "1.0.0"


def initialize_risk_resources():
    """Load existing historical risk resources."""

    inventory = initialize_risk_inventory()

    inspection, quality = initialize_action_plans(
        inventory
    )

    return inventory, inspection, quality


def build_risk_summary(
    request,
    context,
    recommendations,
):
    """Validate and summarize historical risk outputs."""

    validate_request(request)

    building = context["building"]

    assessment = context["assessment"]

    scores = context["scores"]

    ranking = context["ranking"]

    assessment_quality = context["assessment_quality"]

    action_plan = recommendations["action_plan"]

    review = recommendations["review_requirements"]

    if (
        building["building_id"] != request.building_id
        or building["site_id"] != request.site_id
        or recommendations["building_id"]
        != request.building_id
        or recommendations["site_id"]
        != request.site_id
    ):
        raise RuntimeError(
            "Risk output identity mismatch."
        )

    expected_window = {
        "start_date": request.start_date.isoformat(),
        "end_date": request.end_date.isoformat(),
    }

    if context["requested_window"] != expected_window:
        raise RuntimeError(
            "Risk output request window mismatch."
        )

    if (
        assessment["scope"] != RISK_ASSESSMENT_SCOPE
        or recommendations["assessment_scope"]
        != RISK_ASSESSMENT_SCOPE
    ):
        raise RuntimeError(
            "Historical assessment scope mismatch."
        )

    if (
        assessment["assessment_status"]
        != recommendations["assessment_status"]
    ):
        raise RuntimeError(
            "Risk assessment status mismatch."
        )

    if (
        assessment["inspection_priority"]
        != recommendations["inspection_priority"]
    ):
        raise RuntimeError(
            "Inspection priority mismatch."
        )

    score_available = (
        scores["composite_risk_score"] is not None
    )

    if (
        assessment["risk_score_available"]
        != score_available
    ):
        raise RuntimeError(
            "Risk score availability mismatch."
        )

    if not score_available:

        if ranking["global_risk_rank"] is not None:
            raise RuntimeError(
                "Unscored building has a global rank."
            )

    priority = assessment["inspection_priority"]

    expected_inspection = priority in [
        "High",
        "Critical",
    ]

    expected_quality = not score_available

    if (
        action_plan["in_inspection_action_plan"]
        != expected_inspection
    ):
        raise RuntimeError(
            "Inspection plan membership mismatch."
        )

    if (
        action_plan["in_data_quality_action_plan"]
        != expected_quality
    ):
        raise RuntimeError(
            "Data quality plan membership mismatch."
        )

    if expected_inspection:

        expected_category = (
            "Priority Technical Inspection"
        )

        expected_source = "Inspection Action Plan"

        position = action_plan[
            "inspection_action_plan_position"
        ]

        if position is None or position < 1:
            raise RuntimeError(
                "Invalid inspection plan position."
            )

    elif expected_quality:

        expected_category = "Data Quality Review"

        expected_source = "Data Quality Action Plan"

    else:

        expected_category = (
            "Routine Engineering Review"
        )

        expected_source = "Historical Risk Inventory"

    if (
        recommendations["action_category"]
        != expected_category
    ):
        raise RuntimeError(
            "Engineering action category mismatch."
        )

    if (
        recommendations["recommendation_source"]
        != expected_source
    ):
        raise RuntimeError(
            "Recommendation source mismatch."
        )

    if not expected_inspection:

        if action_plan[
            "inspection_action_plan_position"
        ] is not None:
            raise RuntimeError(
                "Unexpected inspection plan position."
            )

    actions = recommendations["recommended_actions"]

    if not isinstance(actions, list):
        raise RuntimeError(
            "Invalid recommendation output type."
        )

    if not all(
        isinstance(action, str) and action.strip()
        for action in actions
    ):
        raise RuntimeError(
            "Invalid engineering recommendation."
        )

    if len(actions) != len(set(actions)):
        raise RuntimeError(
            "Duplicate engineering recommendations."
        )

    if (
        recommendations["recommendation_count"]
        != len(actions)
    ):
        raise RuntimeError(
            "Recommendation count mismatch."
        )

    if (
        recommendations["recommendations_available"]
        != bool(actions)
    ):
        raise RuntimeError(
            "Recommendation availability mismatch."
        )

    for key in [
        "data_review_required",
        "confidence_review_required",
        "assessment_limitation",
    ]:

        if review[key] != assessment_quality[key]:
            raise RuntimeError(
                f"Review requirement mismatch: {key}"
            )

    context_methodology = context["methodology"]

    recommendation_methodology = (
        recommendations["methodology"]
    )

    if (
        context_methodology["retrospective_assessment"]
        is not True
        or recommendation_methodology[
            "historical_recommendations"
        ] is not True
        or context_methodology[
            "may_include_data_outside_requested_window"
        ] is not True
    ):
        raise RuntimeError(
            "Historical methodology mismatch."
        )

    for key in [
        "date_specific_risk_score",
        "risk_score_recalculated",
        "validated_failure_probability",
        "confirmed_fault_detection",
        "energy_savings_estimated",
    ]:

        if context_methodology[key] is not False:
            raise RuntimeError(
                f"Invalid risk methodology: {key}"
            )

    for key in [
        "date_specific_recommendations",
        "risk_score_recalculated",
        "new_fault_diagnosis_generated",
        "automatic_equipment_control",
        "energy_savings_estimated",
    ]:

        if recommendation_methodology[key] is not False:
            raise RuntimeError(
                f"Invalid recommendation methodology: {key}"
            )

    if recommendation_methodology[
        "engineering_verification_required"
    ] is not True:
        raise RuntimeError(
            "Engineering verification must be required."
        )

    summary = {
        "risk_output_version": RISK_OUTPUT_VERSION,

        "building": dict(building),

        "requested_window": dict(expected_window),

        "assessment_scope": RISK_ASSESSMENT_SCOPE,

        "assessment_status":
            assessment["assessment_status"],

        "risk_score_available": score_available,

        "composite_risk_score":
            scores["composite_risk_score"],

        "structural_risk_score":
            scores["structural_risk_score"],

        "operational_risk_score":
            scores["operational_risk_score"],

        "inspection_priority": priority,

        "global_risk_rank":
            ranking["global_risk_rank"],

        "site_risk_rank":
            ranking["site_risk_rank"],

        "usage_risk_rank":
            ranking["usage_risk_rank"],

        "risk_percentile":
            ranking["risk_percentile"],

        "dominant_risk_group":
            context["risk_drivers"][
                "dominant_risk_group"
            ],

        "main_risk_drivers": [
            dict(driver)
            for driver in context["risk_drivers"][
                "top_drivers"
            ]
        ],

        "action_category": expected_category,

        "recommendation_source": expected_source,

        "recommendation_count": len(actions),

        "recommendations_available": bool(actions),

        "action_plan": dict(action_plan),

        "assessment_quality": {
            "normalized_indicator_coverage_pct":
                assessment_quality[
                    "normalized_indicator_coverage_pct"
                ],

            "available_risk_weight_pct":
                assessment_quality[
                    "available_risk_weight_pct"
                ],

            "calibration_confidence":
                assessment_quality[
                    "calibration_confidence"
                ],

            "critical_threshold_low_support":
                assessment_quality[
                    "critical_threshold_low_support"
                ],

            **review,
        },

        "methodology": {
            "retrospective_assessment": True,

            "date_specific_risk_score": False,

            "date_specific_recommendations": False,

            "risk_score_recalculated": False,

            "may_include_data_outside_requested_window":
                True,

            "validated_failure_probability": False,

            "confirmed_fault_detection": False,

            "new_fault_diagnosis_generated": False,

            "automatic_equipment_control": False,

            "engineering_verification_required": True,

            "energy_savings_estimated": False,

            "retraining_performed": False,
        },

        "integrity": {
            "building_identity_validated": True,

            "request_window_validated": True,

            "assessment_consistency_validated": True,

            "action_plan_consistency_validated": True,

            "recommendation_accounting_validated": True,

            "review_requirements_validated": True,

            "historical_scope_validated": True,

            "methodology_validated": True,
        },

        "limitations": list(dict.fromkeys(
            [
                *context["limitations"],
                *recommendations["limitations"],
            ]
        )),
    }

    json.dumps(summary, allow_nan=False)

    return summary


def generate_risk_output(
    request,
    inventory,
    inspection,
    quality,
):
    """Generate historical risk context and actions."""

    context = get_historical_risk_context(
        request,
        inventory,
    )

    recommendations = get_engineering_recommendations(
        request,
        inventory,
        inspection,
        quality,
    )

    summary = build_risk_summary(
        request,
        context,
        recommendations,
    )

    json.dumps(
        {
            "historical_risk_context": context,
            "inspection_recommendations":
                recommendations,
            "risk_summary": summary,
        },
        allow_nan=False,
    )

    return context, recommendations, summary
