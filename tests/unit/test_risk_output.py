"""Unit tests for structured historical risk output."""

import json
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pipeline.risk_output import (
    initialize_risk_resources,
    build_risk_summary,
    generate_risk_output,
)


pytestmark = pytest.mark.unit


@pytest.fixture
def risk_resources(
    synthetic_risk_inventory,
    synthetic_inspection_plan,
    synthetic_data_quality_plan,
):
    return (
        synthetic_risk_inventory,
        synthetic_inspection_plan,
        synthetic_data_quality_plan,
    )


@pytest.fixture
def risk_outputs(risk_resources, valid_request):
    return generate_risk_output(
        valid_request, *risk_resources
    )


def test_initialize_risk_resources(risk_resources):
    inventory, inspection, quality = risk_resources

    with patch(
        "pipeline.risk_output.initialize_risk_inventory",
        return_value=inventory,
    ) as inventory_loader, patch(
        "pipeline.risk_output.initialize_action_plans",
        return_value=(inspection, quality),
    ) as plan_loader:

        result = initialize_risk_resources()

        inventory_loader.assert_called_once()
        plan_loader.assert_called_once_with(inventory)

        assert all(
            actual is expected
            for actual, expected in zip(result, risk_resources)
        )


@pytest.mark.parametrize(
    "row, score, priority, rank",
    [
        (0, 65, "Critical", 1),
        (1, 20, "High", 2),
        (2, 9, "Moderate", 3),
        (3, 3, "Low", 4),
        (4, None, "Insufficient Data", None),
        (5, None, "Not Evaluated", None),
    ],
)
def test_complete_risk_stage(
    risk_resources, valid_request, row, score, priority, rank
):
    request = replace(
        valid_request,
        building_id=risk_resources[0].iloc[row]["building_id"],
    )

    context, recommendations, summary = generate_risk_output(
        request, *risk_resources
    )

    assert summary["composite_risk_score"] == score
    assert summary["risk_score_available"] == (score is not None)
    assert summary["inspection_priority"] == priority
    assert summary["global_risk_rank"] == rank

    assert summary["building"] == context["building"]

    assert summary["recommendation_count"] == (
        recommendations["recommendation_count"]
    )

    assert summary["action_category"] == (
        recommendations["action_category"]
    )

    assert all(summary["integrity"].values())

    for output in [context, recommendations, summary]:
        assert json.loads(
            json.dumps(output, allow_nan=False)
        ) == output


@pytest.mark.parametrize(
    "target, path, value, message",
    [
        ("context", ("building", "building_id"),
         "Wrong_ID", "Risk output identity mismatch"),
        ("context", ("building", "site_id"),
         "Wrong_ID", "Risk output identity mismatch"),
        ("recommendations", ("building_id",),
         "Wrong_ID", "Risk output identity mismatch"),
        ("recommendations", ("site_id",),
         "Wrong_ID", "Risk output identity mismatch"),
        ("context", ("requested_window", "start_date"),
         "2017-11-01", "Risk output request window mismatch"),
        ("context", ("requested_window", "end_date"),
         "2017-11-01", "Risk output request window mismatch"),
        ("context", ("assessment", "scope"),
         "Live", "Historical assessment scope mismatch"),
        ("recommendations", ("assessment_scope",),
         "Live", "Historical assessment scope mismatch"),
        ("recommendations", ("assessment_status",),
         "Unknown", "Risk assessment status mismatch"),
        ("recommendations", ("inspection_priority",),
         "Low", "Inspection priority mismatch"),
        ("context", ("assessment", "risk_score_available"),
         False, "Risk score availability mismatch"),
        ("recommendations", ("action_plan", "in_inspection_action_plan"),
         False, "Inspection plan membership mismatch"),
        ("recommendations", ("action_plan", "in_data_quality_action_plan"),
         True, "Data quality plan membership mismatch"),
        ("recommendations", ("action_plan", "inspection_action_plan_position"),
         None, "Invalid inspection plan position"),
        ("recommendations", ("action_plan", "inspection_action_plan_position"),
         0, "Invalid inspection plan position"),
        ("recommendations", ("action_plan", "inspection_action_plan_position"),
         -1, "Invalid inspection plan position"),
        ("recommendations", ("action_category",),
         "Unknown", "Engineering action category mismatch"),
        ("recommendations", ("recommendation_source",),
         "Unknown", "Recommendation source mismatch"),
        ("recommendations", ("recommended_actions",),
         "Invalid", "Invalid recommendation output type"),
        ("recommendations", ("recommended_actions",),
         [" "], "Invalid engineering recommendation"),
        ("recommendations", ("recommended_actions",),
         [123], "Invalid engineering recommendation"),
        ("recommendations", ("recommended_actions",),
         ["A", "A"], "Duplicate engineering recommendations"),
        ("recommendations", ("recommendation_count",),
         999, "Recommendation count mismatch"),
        ("recommendations", ("recommendations_available",),
         False, "Recommendation availability mismatch"),
        ("recommendations", ("review_requirements", "assessment_limitation"),
         "Changed", "Review requirement mismatch"),
        ("context", ("methodology", "retrospective_assessment"),
         False, "Historical methodology mismatch"),
        ("context", ("methodology", "may_include_data_outside_requested_window"),
         False, "Historical methodology mismatch"),
        ("recommendations", ("methodology", "historical_recommendations"),
         False, "Historical methodology mismatch"),
        ("recommendations", ("methodology", "engineering_verification_required"),
         False, "Engineering verification must be required"),
    ],
)
def test_risk_summary_consistency(
    risk_outputs, valid_request, target, path, value, message
):
    context, recommendations, _ = deepcopy(risk_outputs)

    selected = (
        context if target == "context" else recommendations
    )

    for key in path[:-1]:
        selected = selected[key]

    selected[path[-1]] = value

    with pytest.raises(RuntimeError, match=message):
        build_risk_summary(
            valid_request, context, recommendations
        )


@pytest.mark.parametrize(
    "key",
    [
        "data_review_required",
        "confidence_review_required",
    ],
)
def test_review_requirement_mismatch(
    risk_outputs, valid_request, key
):
    context, recommendations, _ = deepcopy(risk_outputs)

    review = recommendations["review_requirements"]
    review[key] = not review[key]

    with pytest.raises(RuntimeError, match="Review requirement mismatch"):
        build_risk_summary(
            valid_request, context, recommendations
        )


@pytest.mark.parametrize(
    "key",
    [
        "date_specific_risk_score",
        "risk_score_recalculated",
        "validated_failure_probability",
        "confirmed_fault_detection",
        "energy_savings_estimated",
    ],
)
def test_invalid_risk_methodology(
    risk_outputs, valid_request, key
):
    context, recommendations, _ = deepcopy(risk_outputs)
    context["methodology"][key] = True

    with pytest.raises(RuntimeError, match="Invalid risk methodology"):
        build_risk_summary(
            valid_request, context, recommendations
        )


@pytest.mark.parametrize(
    "key",
    [
        "date_specific_recommendations",
        "risk_score_recalculated",
        "new_fault_diagnosis_generated",
        "automatic_equipment_control",
        "energy_savings_estimated",
    ],
)
def test_invalid_recommendation_methodology(
    risk_outputs, valid_request, key
):
    context, recommendations, _ = deepcopy(risk_outputs)
    recommendations["methodology"][key] = True

    with pytest.raises(RuntimeError, match="Invalid recommendation methodology"):
        build_risk_summary(
            valid_request, context, recommendations
        )


def test_unscored_building_with_rank(
    risk_resources, valid_request
):
    request = replace(
        valid_request,
        building_id=risk_resources[0].iloc[4]["building_id"],
    )

    context, recommendations, _ = generate_risk_output(
        request, *risk_resources
    )

    context["ranking"]["global_risk_rank"] = 5

    with pytest.raises(RuntimeError, match="Unscored building has a global rank"):
        build_risk_summary(request, context, recommendations)


@pytest.mark.parametrize("row", [2, 3, 4, 5])
def test_unexpected_inspection_position(
    risk_resources, valid_request, row
):
    request = replace(
        valid_request,
        building_id=risk_resources[0].iloc[row]["building_id"],
    )

    context, recommendations, _ = generate_risk_output(
        request, *risk_resources
    )

    recommendations["action_plan"][
        "inspection_action_plan_position"
    ] = 1

    with pytest.raises(RuntimeError, match="Unexpected inspection plan position"):
        build_risk_summary(request, context, recommendations)


def test_strict_json_rejects_infinite_risk(
    risk_outputs, valid_request
):
    context, recommendations, _ = deepcopy(risk_outputs)
    context["scores"]["structural_risk_score"] = np.inf

    with pytest.raises(ValueError):
        build_risk_summary(
            valid_request, context, recommendations
        )


def test_invalid_risk_summary_request(risk_outputs):
    context, recommendations, _ = risk_outputs

    with pytest.raises(TypeError):
        build_risk_summary(None, context, recommendations)


def test_summary_limitations_deduplicated(
    risk_outputs, valid_request
):
    context, recommendations, _ = deepcopy(risk_outputs)

    context["limitations"].append("Shared limitation")
    recommendations["limitations"].append("Shared limitation")

    summary = build_risk_summary(
        valid_request, context, recommendations
    )

    assert summary["limitations"].count("Shared limitation") == 1


def test_risk_summary_methodology(risk_outputs):
    _, _, summary = risk_outputs
    methodology = summary["methodology"]

    for key in [
        "retrospective_assessment",
        "may_include_data_outside_requested_window",
        "engineering_verification_required",
    ]:
        assert methodology[key] is True

    for key in [
        "date_specific_risk_score",
        "date_specific_recommendations",
        "risk_score_recalculated",
        "validated_failure_probability",
        "confirmed_fault_detection",
        "new_fault_diagnosis_generated",
        "automatic_equipment_control",
        "energy_savings_estimated",
        "retraining_performed",
    ]:
        assert methodology[key] is False


def test_risk_summary_nonmutation(
    risk_outputs, valid_request
):
    context, recommendations, _ = risk_outputs

    original_context = deepcopy(context)
    original_recommendations = deepcopy(recommendations)

    build_risk_summary(
        valid_request, context, recommendations
    )

    assert context == original_context
    assert recommendations == original_recommendations


def test_complete_risk_stage_determinism(
    risk_resources, valid_request
):
    originals = [
        frame.copy(deep=True) for frame in risk_resources
    ]

    first = generate_risk_output(
        valid_request, *risk_resources
    )

    second = generate_risk_output(
        valid_request, *risk_resources
    )

    assert first == second

    for frame, original in zip(risk_resources, originals):
        pd.testing.assert_frame_equal(frame, original)
