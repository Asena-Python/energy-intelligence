"""Unit tests for historical engineering recommendations."""

import json
from dataclasses import replace
from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pipeline.config import (
    INSPECTION_ACTION_PLAN_PATH,
    DATA_QUALITY_ACTION_PLAN_PATH,
)
from pipeline.recommendations import (
    REQUIRED_INSPECTION_COLUMNS,
    REQUIRED_QUALITY_COLUMNS,
    split_recommendations,
    validate_action_plans,
    initialize_action_plans,
    get_engineering_recommendations,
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


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, []),
        (np.nan, []),
        (pd.NA, []),
        ("", []),
        ("   ", []),
        ("| |", []),
        ("Inspect meter", ["Inspect meter"]),
        (" A | B ", ["A", "B"]),
        ("A|B|A|C|B", ["A", "B", "C"]),
        ("A|||B|", ["A", "B"]),
        ("A|a", ["A", "a"]),
    ],
)
def test_split_recommendations(value, expected):
    assert split_recommendations(value) == expected


@pytest.mark.parametrize("value", [1, 1.5, True])
def test_invalid_recommendation_text(value):
    with pytest.raises(TypeError, match="Recommendation text must be a string"):
        split_recommendations(value)


def test_valid_action_plans(risk_resources):
    summary = validate_action_plans(*risk_resources)

    assert summary == {
        "inspection_candidates": 2,
        "data_quality_candidates": 2,
        "membership_validated": True,
        "identity_validated": True,
    }


@pytest.mark.parametrize(
    "column",
    ["general_inspection_action", "engineering_recommendations"],
)
def test_missing_inventory_recommendations(risk_resources, column):
    inventory, inspection, quality = risk_resources

    with pytest.raises(ValueError, match="Missing inventory recommendation columns"):
        validate_action_plans(
            inventory.drop(columns=column),
            inspection,
            quality,
        )


@pytest.mark.parametrize("position", [1, 2])
@pytest.mark.parametrize("value", [None, [], {}, 123, "plan"])
def test_invalid_plan_type(risk_resources, position, value):
    resources = list(risk_resources)
    resources[position] = value

    with pytest.raises(TypeError, match="plan must be a DataFrame"):
        validate_action_plans(*resources)


@pytest.mark.parametrize(
    "position, column",
    [
        *[(1, column) for column in REQUIRED_INSPECTION_COLUMNS],
        *[(2, column) for column in REQUIRED_QUALITY_COLUMNS],
    ],
)
def test_missing_plan_columns(risk_resources, position, column):
    resources = list(risk_resources)
    resources[position] = resources[position].drop(columns=column)

    with pytest.raises(ValueError, match="plan columns"):
        validate_action_plans(*resources)


@pytest.mark.parametrize("position", [1, 2])
def test_duplicate_plan_columns(risk_resources, position):
    resources = list(risk_resources)
    plan = resources[position]

    resources[position] = pd.concat(
        [plan, plan[["building_id"]]], axis=1
    )

    with pytest.raises(ValueError, match="Duplicate .* plan columns"):
        validate_action_plans(*resources)


@pytest.mark.parametrize("position", [1, 2])
@pytest.mark.parametrize("column", ["building_id", "site_id"])
def test_missing_plan_identity(risk_resources, position, column):
    resources = list(risk_resources)
    plan = resources[position].copy()
    plan.loc[plan.index[0], column] = None
    resources[position] = plan

    with pytest.raises(ValueError, match="Missing .* identity"):
        validate_action_plans(*resources)


@pytest.mark.parametrize("position", [1, 2])
def test_duplicate_plan_building(risk_resources, position):
    resources = list(risk_resources)
    plan = resources[position]

    resources[position] = pd.concat(
        [plan, plan.iloc[[0]]], ignore_index=True
    )

    with pytest.raises(ValueError, match="Duplicate .* building identity"):
        validate_action_plans(*resources)


@pytest.mark.parametrize("position", [1, 2])
@pytest.mark.parametrize("column", ["building_id", "site_id"])
def test_plan_identity_mismatch(risk_resources, position, column):
    resources = list(risk_resources)
    plan = resources[position].copy()
    plan.loc[plan.index[0], column] = "Unknown_ID"
    resources[position] = plan

    with pytest.raises(ValueError, match="plan identity mismatch"):
        validate_action_plans(*resources)


@pytest.mark.parametrize("position", [1, 2])
@pytest.mark.parametrize("value", [None, "", "  ", "| |"])
def test_empty_plan_recommendations(
    risk_resources, position, value
):
    resources = list(risk_resources)
    plan = resources[position].copy()

    plan.loc[
        plan.index[0], "engineering_recommendations"
    ] = value

    resources[position] = plan

    with pytest.raises(ValueError, match="Empty .* recommendations"):
        validate_action_plans(*resources)


@pytest.mark.parametrize("position", [1, 2])
def test_missing_plan_membership(risk_resources, position):
    resources = list(risk_resources)
    resources[position] = resources[position].iloc[1:]

    with pytest.raises(ValueError, match="plan membership mismatch"):
        validate_action_plans(*resources)


@pytest.mark.parametrize(
    "position, column, value, message",
    [
        (1, "inspection_priority", "Low",
         "Inspection priority mismatch"),
        (1, "composite_risk_score", 99.0,
         "Inspection risk score mismatch"),
        (2, "risk_assessment_status", "Complete Assessment",
         "Data quality assessment mismatch"),
    ],
)
def test_plan_assessment_mismatch(
    risk_resources, position, column, value, message
):
    resources = list(risk_resources)
    plan = resources[position].copy()
    plan.loc[plan.index[0], column] = value
    resources[position] = plan

    with pytest.raises(ValueError, match=message):
        validate_action_plans(*resources)


def test_initialize_action_plans(risk_resources):
    inventory, inspection, quality = risk_resources

    with patch(
        "pipeline.recommendations.load_inspection_action_plan",
        return_value=inspection,
    ) as inspection_loader, patch(
        "pipeline.recommendations.load_data_quality_action_plan",
        return_value=quality,
    ) as quality_loader:

        result = initialize_action_plans(inventory)

        inspection_loader.assert_called_once_with(
            INSPECTION_ACTION_PLAN_PATH
        )

        quality_loader.assert_called_once_with(
            DATA_QUALITY_ACTION_PLAN_PATH
        )

        assert result[0] is inspection
        assert result[1] is quality


@pytest.mark.parametrize(
    "loader",
    [
        "load_inspection_action_plan",
        "load_data_quality_action_plan",
    ],
)
def test_action_plan_loading_failure(risk_resources, loader):
    inventory, inspection, quality = risk_resources

    with patch(
        "pipeline.recommendations.load_inspection_action_plan",
        return_value=inspection,
    ) as first, patch(
        "pipeline.recommendations.load_data_quality_action_plan",
        return_value=quality,
    ) as second:

        selected = (
            first if loader == "load_inspection_action_plan"
            else second
        )

        selected.side_effect = FileNotFoundError("Plan unavailable")

        with pytest.raises(FileNotFoundError):
            initialize_action_plans(inventory)


@pytest.mark.parametrize(
    "row, category, source, inspection_flag, quality_flag",
    [
        (0, "Priority Technical Inspection",
         "Inspection Action Plan", True, False),
        (1, "Priority Technical Inspection",
         "Inspection Action Plan", True, False),
        (2, "Routine Engineering Review",
         "Historical Risk Inventory", False, False),
        (3, "Routine Engineering Review",
         "Historical Risk Inventory", False, False),
        (4, "Data Quality Review",
         "Data Quality Action Plan", False, True),
        (5, "Data Quality Review",
         "Data Quality Action Plan", False, True),
    ],
)
def test_recommendation_routing(
    risk_resources,
    valid_request,
    row, category, source, inspection_flag, quality_flag,
):
    inventory = risk_resources[0]

    request = replace(
        valid_request,
        building_id=inventory.iloc[row]["building_id"],
    )

    result = get_engineering_recommendations(
        request, *risk_resources
    )

    assert result["action_category"] == category
    assert result["recommendation_source"] == source
    assert result["building_id"] == request.building_id
    assert result["site_id"] == request.site_id

    plan = result["action_plan"]

    assert plan["in_inspection_action_plan"] is inspection_flag
    assert plan["in_data_quality_action_plan"] is quality_flag

    if inspection_flag:
        assert plan["inspection_action_plan_position"] >= 1
    else:
        assert plan["inspection_action_plan_position"] is None

    if quality_flag:
        assert plan["data_gap_type"] is not None
    else:
        assert plan["data_gap_type"] is None

    actions = result["recommended_actions"]

    assert len(actions) == len(set(actions))
    assert result["recommendation_count"] == len(actions)
    assert result["recommendations_available"] is True

    assert json.loads(
        json.dumps(result, allow_nan=False)
    ) == result


def test_recommendation_deduplication(
    risk_resources, valid_request
):
    result = get_engineering_recommendations(
        valid_request, *risk_resources
    )

    assert result["recommended_actions"] == [
        "Review energy performance",
        "Verify meter readings",
        "Inspect operating schedules",
    ]


def test_empty_routine_recommendations(
    risk_resources, valid_request
):
    inventory, inspection, quality = risk_resources
    inventory = inventory.copy()

    request = replace(
        valid_request,
        building_id=inventory.iloc[3]["building_id"],
    )

    index = inventory.index[3]

    inventory.loc[index, "general_inspection_action"] = None
    inventory.loc[index, "engineering_recommendations"] = ""

    result = get_engineering_recommendations(
        request, inventory, inspection, quality
    )

    assert result["recommended_actions"] == []
    assert result["recommendation_count"] == 0
    assert result["recommendations_available"] is False


def test_unknown_recommendation_building(
    risk_resources, valid_request
):
    request = replace(
        valid_request, building_id="Unknown_Building"
    )

    with pytest.raises(ValueError, match="Unknown recommendation building"):
        get_engineering_recommendations(request, *risk_resources)


def test_recommendation_site_mismatch(
    risk_resources, valid_request
):
    request = replace(valid_request, site_id="Wrong_Site")

    with pytest.raises(ValueError, match="Recommendation site identity mismatch"):
        get_engineering_recommendations(request, *risk_resources)


def test_invalid_recommendation_request(risk_resources):
    with pytest.raises(TypeError):
        get_engineering_recommendations(None, *risk_resources)


def test_recommendation_window_independence(
    risk_resources, valid_request
):
    other_request = replace(
        valid_request,
        start_date=date(2017, 12, 1),
        end_date=date(2017, 12, 7),
    )

    first = get_engineering_recommendations(
        valid_request, *risk_resources
    )

    second = get_engineering_recommendations(
        other_request, *risk_resources
    )

    assert first == second


def test_recommendation_methodology(
    risk_resources, valid_request
):
    result = get_engineering_recommendations(
        valid_request, *risk_resources
    )

    methodology = result["methodology"]

    assert methodology["historical_recommendations"] is True
    assert methodology["engineering_verification_required"] is True

    for key in [
        "date_specific_recommendations",
        "risk_score_recalculated",
        "new_fault_diagnosis_generated",
        "automatic_equipment_control",
        "energy_savings_estimated",
    ]:
        assert methodology[key] is False


def test_recommendation_nonmutation(
    risk_resources, valid_request
):
    originals = [
        frame.copy(deep=True) for frame in risk_resources
    ]

    get_engineering_recommendations(
        valid_request, *risk_resources
    )

    for frame, original in zip(risk_resources, originals):
        pd.testing.assert_frame_equal(frame, original)
