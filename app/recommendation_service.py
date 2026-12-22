"""Engineering inspection recommendation analytics.

This module structures existing risk assessment recommendations
for dashboard consumption without recalculating risk scores.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.risk_driver_service import (
    RISK_DRIVER_CONFIG,
    get_risk_driver_data,
)

from app.risk_service import PRIORITY_LEVELS


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METHODOLOGY_PATH = (
    PROJECT_ROOT
    / "reports"
    / "risk_scoring"
    / "final_risk_methodology.json"
)


RECOMMENDATION_GROUPS = (
    "General Inspection Action",
    "Risk Driver Recommendation",
    "Data Quality Action",
    "Assessment Confidence",
)


DRIVER_POSITIONS = (
    "primary",
    "secondary",
    "tertiary",
)


CONFIDENCE_ACTION = (
    "Verify assessment limitations before "
    "confirming engineering actions."
)


REQUIRED_COLUMNS = (
    "building_id",
    "site_id",
    "primaryspaceusage",
    "inspection_priority",
    "risk_assessment_status",
    "composite_risk_score",
    "global_risk_rank",
    "general_inspection_action",
    "engineering_recommendations",
    "assessment_limitation",
    "identified_risk_driver_count",
    "priority_inspection_flag",
    "data_review_required",
    "confidence_review_required",
    *(
        f"{position}_{field}"
        for position in DRIVER_POSITIONS
        for field in (
            "risk_driver",
            "risk_indicator",
            "risk_contribution",
        )
    ),
)


def load_recommendation_config():
    """Load and validate the original engineering rules."""

    with METHODOLOGY_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        methodology = json.load(file)

    config = methodology["configurations"]["recommendations"]

    rules = config["engineering_rules"]

    if set(rules) != set(RISK_DRIVER_CONFIG):
        raise ValueError(
            "Engineering rules do not match risk indicators."
        )

    if config["top_risk_driver_count"] != 3:
        raise ValueError(
            "Expected three ranked risk drivers."
        )

    for indicator, rule in rules.items():

        if rule["driver"] != RISK_DRIVER_CONFIG[indicator]["label"]:
            raise ValueError(
                f"Risk driver label mismatch: {indicator}"
            )

        recommendation = rule.get("recommendation")

        if (
            not isinstance(recommendation, str)
            or not recommendation.strip()
        ):
            raise ValueError(
                f"Invalid engineering rule: {indicator}"
            )

    if len({
        rule["recommendation"]
        for rule in rules.values()
    }) != len(rules):
        raise ValueError(
            "Duplicate engineering recommendation rules."
        )

    return config


def parse_recommendations(value):
    """Split stored recommendations without changing their meaning."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            "Engineering recommendations must be non-empty strings."
        )

    actions = [
        action.strip()
        for action in value.split("|")
    ]

    if not all(actions):
        raise ValueError(
            "Empty recommendation segment detected."
        )

    if len(actions) != len(set(actions)):
        raise ValueError(
            "Duplicate recommendation segment detected."
        )

    return actions


def get_recommendation_data(inventory):
    """Validate and prepare existing engineering recommendations."""

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in inventory.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing recommendation columns: {missing_columns}"
        )

    result = inventory.copy(deep=True)

    if result["building_id"].isna().any():
        raise ValueError("Missing building IDs.")

    if not result["building_id"].is_unique:
        raise ValueError("Duplicate building IDs.")

    if not result["inspection_priority"].isin(
        PRIORITY_LEVELS
    ).all():
        raise ValueError("Invalid inspection priority.")

    config = load_recommendation_config()
    rules = config["engineering_rules"]

    # Validate existing scored risk driver information
    get_risk_driver_data(result)

    parsed_actions = []
    recommendation_counts = []
    driver_counts = []
    confidence_actions = []
    recommendation_types = []

    for _, row in result.iterrows():

        building_id = row["building_id"]

        actions = parse_recommendations(
            row["engineering_recommendations"]
        )

        scored = pd.notna(
            row["composite_risk_score"]
        )

        driver_count = 0

        if scored:

            if row["inspection_priority"] not in (
                "Critical", "High", "Moderate", "Low"
            ):
                raise ValueError(
                    f"Invalid scored priority: {building_id}"
                )

            expected_actions = [
                row["general_inspection_action"]
            ]

            for position in DRIVER_POSITIONS:

                indicator = row[
                    f"{position}_risk_indicator"
                ]

                if pd.isna(indicator):
                    continue

                if indicator not in rules:
                    raise ValueError(
                        f"Unknown risk indicator: {building_id}"
                    )

                rule = rules[indicator]

                if row[f"{position}_risk_driver"] != rule["driver"]:
                    raise ValueError(
                        f"Risk driver mismatch: {building_id}"
                    )

                expected_actions.append(
                    rule["recommendation"]
                )

                driver_count += 1

            expected_count = min(
                int(row["identified_risk_driver_count"]),
                config["top_risk_driver_count"],
            )

            if driver_count != expected_count:
                raise ValueError(
                    f"Risk driver count mismatch: {building_id}"
                )

            if driver_count == 0:
                expected_actions.append(
                    "Continue routine monitoring. No positive "
                    "risk contribution was identified."
                )

            limitation = row["assessment_limitation"]

            has_limitation = (
                pd.notna(limitation)
                and bool(str(limitation).strip())
                and limitation != "No additional flagged limitation"
            )

            if has_limitation:
                expected_actions.append(CONFIDENCE_ACTION)

            if actions != expected_actions:
                raise ValueError(
                    f"Recommendation sequence mismatch: {building_id}"
                )

            recommendation_type = "Engineering Inspection"

        else:

            if row["inspection_priority"] not in (
                "Insufficient Data", "Not Evaluated"
            ):
                raise ValueError(
                    f"Invalid unscored priority: {building_id}"
                )

            if len(actions) != 1:
                raise ValueError(
                    f"Invalid data review actions: {building_id}"
                )

            if row["identified_risk_driver_count"] != 0:
                raise ValueError(
                    f"Unscored building has risk drivers: {building_id}"
                )

            for position in DRIVER_POSITIONS:

                for field in (
                    "risk_driver",
                    "risk_indicator",
                    "risk_contribution",
                ):

                    if pd.notna(row[f"{position}_{field}"]):
                        raise ValueError(
                            f"Unexpected ranked driver: {building_id}"
                        )

            if row["risk_assessment_status"] == "Not Evaluated":

                expected_action = (
                    "Review meter availability, historical "
                    "consumption coverage and anomaly evaluation "
                    "eligibility before assigning risk priority."
                )

            elif row["risk_assessment_status"] == "Insufficient Data":

                expected_action = (
                    "Complete missing structural or operational "
                    "risk indicators before calculating a "
                    "composite inspection risk score."
                )

            else:

                raise ValueError(
                    f"Invalid unscored assessment: {building_id}"
                )

            if actions != [expected_action]:
                raise ValueError(
                    f"Data review recommendation mismatch: {building_id}"
                )

            recommendation_type = "Data Quality Review"

        parsed_actions.append(actions)
        recommendation_counts.append(len(actions))
        driver_counts.append(driver_count)
        confidence_actions.append(
            CONFIDENCE_ACTION in actions
        )
        recommendation_types.append(recommendation_type)

    result["parsed_recommendations"] = pd.Series(
        parsed_actions,
        index=result.index,
        dtype=object,
    )

    result["recommendation_count"] = pd.Series(
        recommendation_counts,
        index=result.index,
        dtype="int64",
    )

    result["driver_recommendation_count"] = pd.Series(
        driver_counts,
        index=result.index,
        dtype="int64",
    )

    result["has_confidence_action"] = pd.Series(
        confidence_actions,
        index=result.index,
        dtype=bool,
    )

    result["recommendation_type"] = pd.Series(
        recommendation_types,
        index=result.index,
        dtype=object,
    )

    return result



BUILDING_RECOMMENDATION_COLUMNS = (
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
)


def get_building_recommendations(inventory, building_id):
    """Return structured engineering actions for one building."""

    if not isinstance(building_id, str) or not building_id.strip():
        raise ValueError("A valid building ID is required.")

    if "building_id" not in inventory.columns:
        raise ValueError("Missing building_id column.")

    selected = inventory.loc[
        inventory["building_id"].eq(building_id)
    ].copy()

    if selected.empty:
        raise ValueError(f"Unknown building: {building_id}")

    if len(selected) != 1:
        raise ValueError(f"Duplicate building ID: {building_id}")

    validated = get_recommendation_data(selected)

    row = validated.iloc[0]

    actions = row["parsed_recommendations"]

    scored = pd.notna(row["composite_risk_score"])

    records = []

    def add_action(
        recommendation,
        action_group,
        driver_position=None,
        risk_indicator=None,
        risk_driver=None,
        risk_group=None,
        risk_contribution=None,
        contribution_share_pct=None,
    ):

        records.append({
            "building_id": building_id,
            "action_order": len(records) + 1,
            "action_group": action_group,
            "driver_position": driver_position,
            "risk_indicator": risk_indicator,
            "risk_driver": risk_driver,
            "risk_group": risk_group,
            "risk_contribution": risk_contribution,
            "contribution_share_pct": contribution_share_pct,
            "recommendation": recommendation,
            "inspection_priority": row["inspection_priority"],
            "assessment_limitation": row["assessment_limitation"],
        })

    if not scored:

        add_action(
            recommendation=actions[0],
            action_group="Data Quality Action",
        )

    else:

        add_action(
            recommendation=actions[0],
            action_group="General Inspection Action",
        )

        action_index = 1

        for position in DRIVER_POSITIONS:

            indicator = row[f"{position}_risk_indicator"]

            if pd.isna(indicator):
                continue

            contribution = float(
                row[f"{position}_risk_contribution"]
            )

            share = (
                contribution
                / float(row["composite_risk_score"])
                * 100
            )

            add_action(
                recommendation=actions[action_index],
                action_group="Risk Driver Recommendation",
                driver_position=position.capitalize(),
                risk_indicator=indicator,
                risk_driver=row[f"{position}_risk_driver"],
                risk_group=RISK_DRIVER_CONFIG[indicator]["group"],
                risk_contribution=contribution,
                contribution_share_pct=share,
            )

            action_index += 1

        if row["driver_recommendation_count"] == 0:

            add_action(
                recommendation=actions[action_index],
                action_group="General Inspection Action",
            )

            action_index += 1

        if row["has_confidence_action"]:

            add_action(
                recommendation=actions[action_index],
                action_group="Assessment Confidence",
            )

    result = pd.DataFrame(
        records,
        columns=BUILDING_RECOMMENDATION_COLUMNS,
    )

    if result["recommendation"].tolist() != actions:
        raise ValueError(
            f"Recommendation reconstruction mismatch: {building_id}"
        )

    return result



def calculate_recommendation_summary(inventory):
    """Calculate portfolio-level engineering recommendation metrics."""

    data = get_recommendation_data(inventory)

    total = len(data)

    scored = data.loc[
        data["composite_risk_score"].notna()
    ]

    unscored = data.loc[
        data["composite_risk_score"].isna()
    ]

    priority = scored.loc[
        scored["inspection_priority"].isin(
            ["Critical", "High"]
        )
    ]

    covered = int(
        data["recommendation_count"].gt(0).sum()
    )

    total_actions = int(
        data["recommendation_count"].sum()
    )

    driver_actions = int(
        data["driver_recommendation_count"].sum()
    )

    confidence_actions = int(
        data["has_confidence_action"].sum()
    )

    data_quality_actions = int(
        unscored["recommendation_count"].sum()
    )

    general_actions = (
        total_actions
        - driver_actions
        - confidence_actions
        - data_quality_actions
    )

    unique_actions = {
        action
        for actions in data["parsed_recommendations"]
        for action in actions
    }

    return {
        "total_buildings": total,
        "scored_buildings": len(scored),
        "unscored_buildings": len(unscored),

        "buildings_with_recommendations": covered,

        "recommendation_coverage_pct": (
            covered / total * 100
            if total else None
        ),

        "total_recommended_actions": total_actions,
        "unique_recommended_actions": len(unique_actions),

        "general_inspection_actions": general_actions,
        "risk_driver_actions": driver_actions,
        "data_quality_actions": data_quality_actions,
        "assessment_confidence_actions": confidence_actions,

        "priority_inspection_buildings": len(priority),

        "critical_buildings": int(
            scored["inspection_priority"]
            .eq("Critical").sum()
        ),

        "high_risk_buildings": int(
            scored["inspection_priority"]
            .eq("High").sum()
        ),

        "data_quality_review_buildings": len(unscored),

        "buildings_with_confidence_actions": confidence_actions,

        "priority_inspection_actions": int(
            priority["recommendation_count"].sum()
        ),

        "mean_actions_per_building": (
            total_actions / total
            if total else None
        ),

        "mean_actions_per_scored_building": (
            float(scored["recommendation_count"].mean())
            if len(scored) else None
        ),

        "mean_driver_actions_per_scored_building": (
            driver_actions / len(scored)
            if len(scored) else None
        ),
    }



RECOMMENDATION_DISTRIBUTION_COLUMNS = (
    "recommendation",
    "action_group",
    "risk_driver",
    "building_count",
    "portfolio_share_pct",
    "action_share_pct",
    "critical_buildings",
    "high_risk_buildings",
    "priority_inspection_buildings",
)


def calculate_recommendation_distribution(inventory):
    """Summarize engineering actions across the selected portfolio."""

    data = get_recommendation_data(inventory)

    if data.empty:
        return pd.DataFrame(
            columns=RECOMMENDATION_DISTRIBUTION_COLUMNS
        )

    config = load_recommendation_config()

    driver_lookup = {
        rule["recommendation"]: rule["driver"]
        for rule in config["engineering_rules"].values()
    }

    total_buildings = len(data)

    total_actions = int(
        data["recommendation_count"].sum()
    )

    records = []

    for _, row in data.iterrows():

        scored = pd.notna(row["composite_risk_score"])

        for action in row["parsed_recommendations"]:

            risk_driver = None

            if not scored:

                action_group = "Data Quality Action"

            elif action == CONFIDENCE_ACTION:

                action_group = "Assessment Confidence"

            elif action in driver_lookup:

                action_group = "Risk Driver Recommendation"

                risk_driver = driver_lookup[action]

            else:

                action_group = "General Inspection Action"

            records.append({
                "building_id": row["building_id"],
                "recommendation": action,
                "action_group": action_group,
                "risk_driver": risk_driver,
                "critical": row["inspection_priority"] == "Critical",
                "high_risk": row["inspection_priority"] == "High",
            })

    actions = pd.DataFrame(records)

    result = (
        actions.groupby(
            [
                "recommendation",
                "action_group",
                "risk_driver",
            ],
            dropna=False,
            as_index=False,
        )
        .agg(
            building_count=("building_id", "nunique"),
            critical_buildings=("critical", "sum"),
            high_risk_buildings=("high_risk", "sum"),
        )
    )

    result["portfolio_share_pct"] = (
        result["building_count"]
        / total_buildings
        * 100
    )

    result["action_share_pct"] = (
        result["building_count"]
        / total_actions
        * 100
    )

    result["priority_inspection_buildings"] = (
        result["critical_buildings"]
        + result["high_risk_buildings"]
    )

    result = (
        result.loc[:, RECOMMENDATION_DISTRIBUTION_COLUMNS]
        .sort_values(
            ["building_count", "recommendation"],
            ascending=[False, True],
        )
        .reset_index(drop=True)
    )

    if result["building_count"].sum() != total_actions:
        raise ValueError(
            "Recommendation distribution count mismatch."
        )

    return result



INSPECTION_ACTION_PLAN_COLUMNS = (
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
)


DATA_QUALITY_ACTION_PLAN_COLUMNS = (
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
)


def get_inspection_action_plan(inventory):
    """Return prioritized engineering inspection actions."""

    data = get_recommendation_data(inventory)

    result = data.loc[
        data["composite_risk_score"].notna()
        & data["inspection_priority"].isin(
            ["Critical", "High"]
        )
    ].copy()

    result = (
        result.sort_values(
            ["composite_risk_score", "building_id"],
            ascending=[False, True],
        )
        .reset_index(drop=True)
    )

    result.insert(
        0,
        "action_plan_rank",
        np.arange(1, len(result) + 1, dtype="int64"),
    )

    return result.loc[
        :, INSPECTION_ACTION_PLAN_COLUMNS
    ].copy()


def get_data_quality_action_plan(inventory):
    """Return data review actions for unscored buildings."""

    data = get_recommendation_data(inventory)

    result = data.loc[
        data["composite_risk_score"].isna()
    ].copy()

    result = (
        result.sort_values(
            ["inspection_priority", "site_id", "building_id"],
            ascending=[True, True, True],
        )
        .reset_index(drop=True)
    )

    return result.loc[
        :, DATA_QUALITY_ACTION_PLAN_COLUMNS
    ].copy()
