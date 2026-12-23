"""Synthetic historical risk and recommendation fixtures."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_risk_inventory(valid_request):
    """Return six deterministic historical risk profiles."""

    profiles = [
        (
            valid_request.building_id,
            "Complete Assessment",
            "Critical",
            65.0,
            1,
        ),
        (
            "Lamb_Synthetic_High",
            "Complete Assessment",
            "High",
            20.0,
            2,
        ),
        (
            "Lamb_Synthetic_Moderate",
            "Partial Assessment",
            "Moderate",
            9.0,
            3,
        ),
        (
            "Lamb_Synthetic_Low",
            "Complete Assessment",
            "Low",
            3.0,
            4,
        ),
        (
            "Lamb_Synthetic_Insufficient",
            "Insufficient Data",
            "Insufficient Data",
            np.nan,
            np.nan,
        ),
        (
            "Lamb_Synthetic_Not_Evaluated",
            "Not Evaluated",
            "Not Evaluated",
            np.nan,
            np.nan,
        ),
    ]

    priority_order = {
        "Critical": 1,
        "High": 2,
        "Moderate": 3,
        "Low": 4,
        "Insufficient Data": 5,
        "Not Evaluated": 6,
    }

    rows = []

    for building, status, priority, score, rank in profiles:

        scored = pd.notna(score)

        partial = status == "Partial Assessment"

        available_count = (
            5 if partial else 7 if scored else 0
        )

        coverage = available_count / 7 * 100

        priority_flag = priority in [
            "High",
            "Critical",
        ]

        rows.append({
            "building_id": building,
            "site_id": valid_request.site_id,
            "primaryspaceusage":
                "Entertainment/public assembly",

            "risk_assessment_status": status,

            "composite_risk_score": score,
            "structural_risk_score": score,
            "operational_risk_score": score,

            "global_risk_rank": rank,
            "site_risk_rank": rank,
            "usage_risk_rank": rank,

            "risk_percentile": (
                (5 - rank) / 4 * 100
                if scored else np.nan
            ),

            "inspection_priority": priority,

            "inspection_priority_order":
                priority_order[priority],

            "priority_inspection_flag":
                priority_flag,

            "data_review_required":
                not scored or partial,

            "confidence_review_required":
                priority_flag or partial,

            "available_risk_indicator_count":
                available_count,

            "available_normalized_indicator_count":
                available_count,

            "normalized_indicator_coverage_pct":
                coverage,

            "available_risk_weight_pct":
                80.0 if partial else 100.0 if scored else 0.0,

            "test_coverage_pct":
                80.0 if partial else 100.0 if scored else 0.0,

            "calibration_confidence":
                "Standard" if scored else None,

            "critical_threshold_low_support":
                priority_flag,

            "dominant_risk_group": (
                "Operational Anomaly Risk"
                if scored else None
            ),

            "identified_risk_driver_count":
                1 if scored else 0,

            "primary_risk_driver": (
                "Frequent Consumption Anomalies"
                if scored else None
            ),

            "secondary_risk_driver": None,
            "tertiary_risk_driver": None,

            "primary_risk_indicator": (
                "anomaly_rate_pct"
                if scored else None
            ),

            "secondary_risk_indicator": None,
            "tertiary_risk_indicator": None,

            "primary_risk_contribution": (
                score * 0.6 if scored else np.nan
            ),

            "secondary_risk_contribution": np.nan,
            "tertiary_risk_contribution": np.nan,

            "primary_driver_share_pct":
                60.0 if scored else np.nan,

            "top_3_driver_share_pct":
                60.0 if scored else np.nan,

            "assessment_limitation": (
                "Synthetic partial coverage"
                if partial
                else "Synthetic missing evidence"
                if not scored
                else None
            ),

            "missing_risk_indicators": (
                "eda_eui_ratio|eda_base_load_excess_pp"
                if partial
                else "All indicators unavailable"
                if not scored
                else None
            ),

            "eda_eui_ratio":
                1.5 if scored and not partial else np.nan,

            "eda_base_load_excess_pp":
                10.0 if scored and not partial else np.nan,

            "eda_peak_to_p99_ratio":
                1.2 if scored else np.nan,

            "anomaly_rate_pct":
                score / 2 if scored else np.nan,

            "critical_rate_pct":
                score / 4 if scored else np.nan,

            "max_event_duration_hours":
                6.0 if scored else np.nan,

            "absolute_deviation_to_consumption_pct":
                score / 5 if scored else np.nan,

            "general_inspection_action": (
                "Review energy performance"
                if scored
                else "Review data completeness"
            ),

            "engineering_recommendations": (
                "Review energy performance | Verify meter readings"
                if scored
                else "Review data completeness | Verify data quality"
            ),
        })

    return pd.DataFrame(rows)


@pytest.fixture
def synthetic_inspection_plan(synthetic_risk_inventory):
    """Return action plans for High and Critical buildings."""

    selected = synthetic_risk_inventory.loc[
        synthetic_risk_inventory[
            "inspection_priority"
        ].isin(["High", "Critical"])
    ].copy()

    selected["action_plan_position"] = np.arange(
        1, len(selected) + 1
    )

    selected["engineering_recommendations"] = (
        "Verify meter readings | Inspect operating schedules"
    )

    return selected[[
        "building_id",
        "site_id",
        "action_plan_position",
        "inspection_priority",
        "composite_risk_score",
        "engineering_recommendations",
    ]].reset_index(drop=True)


@pytest.fixture
def synthetic_data_quality_plan(synthetic_risk_inventory):
    """Return data review plans for unscored buildings."""

    selected = synthetic_risk_inventory.loc[
        synthetic_risk_inventory[
            "composite_risk_score"
        ].isna()
    ].copy()

    selected["data_gap_type"] = (
        "Synthetic missing risk indicators"
    )

    selected["engineering_recommendations"] = (
        "Verify data quality | Restore missing observations"
    )

    return selected[[
        "building_id",
        "site_id",
        "risk_assessment_status",
        "data_gap_type",
        "missing_risk_indicators",
        "engineering_recommendations",
    ]].reset_index(drop=True)


@pytest.fixture
def risk_request_factory(
    valid_request,
    synthetic_risk_inventory,
):
    """Create requests for individual synthetic risk profiles."""

    def create(priority):

        selected = synthetic_risk_inventory.loc[
            synthetic_risk_inventory[
                "inspection_priority"
            ].eq(priority)
        ]

        if len(selected) != 1:

            raise ValueError(
                f"Unknown synthetic priority: {priority}"
            )

        return replace(
            valid_request,
            building_id=selected.iloc[0]["building_id"],
        )

    return create


@pytest.fixture
def invalid_risk_inventory(synthetic_risk_inventory):
    """Return a factory for invalid inventory scenarios."""

    def create(failure_type):

        inventory = synthetic_risk_inventory.copy(deep=True)

        if failure_type == "negative_score":

            inventory.loc[0, "composite_risk_score"] = -1.0

        elif failure_type == "excessive_score":

            inventory.loc[0, "composite_risk_score"] = 101.0

        elif failure_type == "infinite_score":

            inventory.loc[0, "composite_risk_score"] = np.inf

        elif failure_type == "duplicate_building":

            inventory = pd.concat(
                [inventory, inventory.iloc[[0]]],
                ignore_index=True,
            )

        elif failure_type == "missing_identity":

            inventory.loc[0, "building_id"] = None

        elif failure_type == "missing_column":

            inventory = inventory.drop(
                columns=["composite_risk_score"]
            )

        elif failure_type == "invalid_status":

            inventory.loc[0, "risk_assessment_status"] = (
                "Not Evaluated"
            )

        elif failure_type == "invalid_priority":

            inventory.loc[0, "inspection_priority"] = (
                "Unknown"
            )

        elif failure_type == "missing_rank":

            inventory.loc[0, "global_risk_rank"] = np.nan

        elif failure_type == "unscored_rank":

            inventory.loc[4, "global_risk_rank"] = 5.0

        else:

            raise ValueError(
                f"Unknown failure type: {failure_type}"
            )

        return inventory

    return create


@pytest.fixture
def invalid_action_plans(
    synthetic_inspection_plan,
    synthetic_data_quality_plan,
):
    """Return a factory for inconsistent action plans."""

    def create(failure_type):

        inspection = synthetic_inspection_plan.copy(deep=True)

        quality = synthetic_data_quality_plan.copy(deep=True)

        if failure_type == "missing_inspection":

            inspection = inspection.iloc[1:].copy()

        elif failure_type == "missing_quality":

            quality = quality.iloc[1:].copy()

        elif failure_type == "wrong_site":

            inspection.loc[0, "site_id"] = "Unknown_Site"

        elif failure_type == "wrong_score":

            inspection.loc[0, "composite_risk_score"] = 50.0

        elif failure_type == "wrong_priority":

            inspection.loc[0, "inspection_priority"] = "Low"

        elif failure_type == "wrong_status":

            quality.loc[0, "risk_assessment_status"] = (
                "Complete Assessment"
            )

        elif failure_type == "duplicate_inspection":

            inspection = pd.concat(
                [inspection, inspection.iloc[[0]]],
                ignore_index=True,
            )

        elif failure_type == "empty_recommendations":

            inspection.loc[0, "engineering_recommendations"] = ""

        else:

            raise ValueError(
                f"Unknown failure type: {failure_type}"
            )

        return inspection, quality

    return create
