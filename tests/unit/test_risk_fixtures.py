"""Validate deterministic historical risk fixtures."""

import json
from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from pipeline.risk_context import (
    REQUIRED_RISK_COLUMNS,
    validate_risk_inventory,
    get_historical_risk_context,
)

from pipeline.recommendations import (
    validate_action_plans,
)

from pipeline.risk_output import (
    generate_risk_output,
)


pytestmark = pytest.mark.unit


def test_inventory_schema(synthetic_risk_inventory):

    assert set(REQUIRED_RISK_COLUMNS).issubset(
        synthetic_risk_inventory.columns
    )


def test_inventory_record_count(synthetic_risk_inventory):

    assert len(synthetic_risk_inventory) == 6

    assert synthetic_risk_inventory["building_id"].is_unique


def test_inventory_validation(synthetic_risk_inventory):

    summary = validate_risk_inventory(
        synthetic_risk_inventory
    )

    assert summary["total_buildings"] == 6
    assert summary["total_sites"] == 1
    assert summary["scored_buildings"] == 4
    assert summary["unscored_buildings"] == 2

    assert summary["risk_scoring_coverage_pct"] == (
        pytest.approx(4 / 6 * 100)
    )


def test_inspection_plan_membership(
    synthetic_inspection_plan,
):

    assert len(synthetic_inspection_plan) == 2

    assert set(
        synthetic_inspection_plan["inspection_priority"]
    ) == {"High", "Critical"}


def test_quality_plan_membership(
    synthetic_data_quality_plan,
):

    assert len(synthetic_data_quality_plan) == 2

    assert set(
        synthetic_data_quality_plan["risk_assessment_status"]
    ) == {"Insufficient Data", "Not Evaluated"}


def test_action_plan_validation(
    synthetic_risk_inventory,
    synthetic_inspection_plan,
    synthetic_data_quality_plan,
):

    summary = validate_action_plans(
        synthetic_risk_inventory,
        synthetic_inspection_plan,
        synthetic_data_quality_plan,
    )

    assert summary["inspection_candidates"] == 2
    assert summary["data_quality_candidates"] == 2
    assert summary["membership_validated"] is True
    assert summary["identity_validated"] is True


@pytest.mark.parametrize(
    "priority, status, score, category",
    [
        (
            "Critical",
            "Complete Assessment",
            65.0,
            "Priority Technical Inspection",
        ),
        (
            "High",
            "Complete Assessment",
            20.0,
            "Priority Technical Inspection",
        ),
        (
            "Moderate",
            "Partial Assessment",
            9.0,
            "Routine Engineering Review",
        ),
        (
            "Low",
            "Complete Assessment",
            3.0,
            "Routine Engineering Review",
        ),
        (
            "Insufficient Data",
            "Insufficient Data",
            None,
            "Data Quality Review",
        ),
        (
            "Not Evaluated",
            "Not Evaluated",
            None,
            "Data Quality Review",
        ),
    ],
)
def test_all_risk_profiles(
    priority,
    status,
    score,
    category,
    risk_request_factory,
    synthetic_risk_inventory,
    synthetic_inspection_plan,
    synthetic_data_quality_plan,
):

    request = risk_request_factory(priority)

    context, recommendations, summary = (
        generate_risk_output(
            request,
            synthetic_risk_inventory,
            synthetic_inspection_plan,
            synthetic_data_quality_plan,
        )
    )

    assert summary["inspection_priority"] == priority
    assert summary["assessment_status"] == status
    assert summary["composite_risk_score"] == score
    assert summary["action_category"] == category

    assert summary["risk_score_available"] == (
        score is not None
    )

    assert context["assessment"]["scope"] == (
        "Historical Assessment"
    )

    assert recommendations["recommendations_available"]

    assert all(summary["integrity"].values())


def test_unscored_building_has_no_rank(
    risk_request_factory,
    synthetic_risk_inventory,
):

    request = risk_request_factory("Insufficient Data")

    context = get_historical_risk_context(
        request,
        synthetic_risk_inventory,
    )

    assert context["scores"]["composite_risk_score"] is None
    assert context["ranking"]["global_risk_rank"] is None
    assert context["assessment"]["risk_score_available"] is False


def test_historical_risk_window_independence(
    valid_request,
    synthetic_risk_inventory,
):

    second_request = replace(
        valid_request,
        start_date=date(2017, 12, 1),
        end_date=date(2017, 12, 7),
    )

    first = get_historical_risk_context(
        valid_request,
        synthetic_risk_inventory,
    )

    second = get_historical_risk_context(
        second_request,
        synthetic_risk_inventory,
    )

    assert first["scores"] == second["scores"]
    assert first["ranking"] == second["ranking"]

    assert first["requested_window"] != (
        second["requested_window"]
    )

    assert first["methodology"]["date_specific_risk_score"] is False


def test_recommendation_deduplication(
    valid_request,
    synthetic_risk_inventory,
    synthetic_inspection_plan,
    synthetic_data_quality_plan,
):

    _, recommendations, _ = generate_risk_output(
        valid_request,
        synthetic_risk_inventory,
        synthetic_inspection_plan,
        synthetic_data_quality_plan,
    )

    assert recommendations["recommended_actions"] == [
        "Review energy performance",
        "Verify meter readings",
        "Inspect operating schedules",
    ]

    assert recommendations["recommendation_count"] == 3


def test_risk_methodology(
    valid_request,
    synthetic_risk_inventory,
    synthetic_inspection_plan,
    synthetic_data_quality_plan,
):

    _, _, summary = generate_risk_output(
        valid_request,
        synthetic_risk_inventory,
        synthetic_inspection_plan,
        synthetic_data_quality_plan,
    )

    methodology = summary["methodology"]

    assert methodology["retrospective_assessment"] is True

    assert methodology[
        "may_include_data_outside_requested_window"
    ] is True

    assert methodology["risk_score_recalculated"] is False
    assert methodology["validated_failure_probability"] is False
    assert methodology["confirmed_fault_detection"] is False
    assert methodology["energy_savings_estimated"] is False

    assert methodology[
        "engineering_verification_required"
    ] is True


def test_risk_output_json_compatibility(
    risk_request_factory,
    synthetic_risk_inventory,
    synthetic_inspection_plan,
    synthetic_data_quality_plan,
):

    for priority in [
        "Critical",
        "High",
        "Moderate",
        "Low",
        "Insufficient Data",
        "Not Evaluated",
    ]:

        result = generate_risk_output(
            risk_request_factory(priority),
            synthetic_risk_inventory,
            synthetic_inspection_plan,
            synthetic_data_quality_plan,
        )

        serialized = json.dumps(
            result,
            allow_nan=False,
        )

        assert len(json.loads(serialized)) == 3


@pytest.mark.parametrize(
    "failure_type",
    [
        "negative_score",
        "excessive_score",
        "infinite_score",
        "duplicate_building",
        "missing_identity",
        "missing_column",
        "invalid_status",
        "invalid_priority",
        "missing_rank",
        "unscored_rank",
    ],
)
def test_invalid_risk_inventory(
    invalid_risk_inventory,
    failure_type,
):

    with pytest.raises(ValueError):

        validate_risk_inventory(
            invalid_risk_inventory(failure_type)
        )


@pytest.mark.parametrize(
    "failure_type",
    [
        "missing_inspection",
        "missing_quality",
        "wrong_site",
        "wrong_score",
        "wrong_priority",
        "wrong_status",
        "duplicate_inspection",
        "empty_recommendations",
    ],
)
def test_invalid_action_plan(
    synthetic_risk_inventory,
    invalid_action_plans,
    failure_type,
):

    inspection, quality = invalid_action_plans(
        failure_type
    )

    with pytest.raises(ValueError):

        validate_action_plans(
            synthetic_risk_inventory,
            inspection,
            quality,
        )


def test_unknown_building_rejected(
    valid_request,
    synthetic_risk_inventory,
):

    request = replace(
        valid_request,
        building_id="Unknown_Building",
    )

    with pytest.raises(
        ValueError,
        match="Unknown risk building",
    ):

        get_historical_risk_context(
            request,
            synthetic_risk_inventory,
        )


def test_wrong_site_rejected(
    valid_request,
    synthetic_risk_inventory,
):

    request = replace(
        valid_request,
        site_id="Unknown_Site",
    )

    with pytest.raises(
        ValueError,
        match="site identity mismatch",
    ):

        get_historical_risk_context(
            request,
            synthetic_risk_inventory,
        )


def test_risk_resources_not_mutated(
    valid_request,
    synthetic_risk_inventory,
    synthetic_inspection_plan,
    synthetic_data_quality_plan,
):

    resources = [
        synthetic_risk_inventory,
        synthetic_inspection_plan,
        synthetic_data_quality_plan,
    ]

    originals = [
        frame.copy(deep=True)
        for frame in resources
    ]

    generate_risk_output(
        valid_request,
        *resources,
    )

    for frame, original in zip(resources, originals):

        pd.testing.assert_frame_equal(
            frame,
            original,
        )


def test_invalid_fixture_isolation(
    synthetic_risk_inventory,
    invalid_risk_inventory,
):

    invalid = invalid_risk_inventory(
        "negative_score"
    )

    assert invalid.loc[0, "composite_risk_score"] == -1.0

    assert synthetic_risk_inventory.loc[
        0, "composite_risk_score"
    ] == 65.0
