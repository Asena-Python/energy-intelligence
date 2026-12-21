"""
Energy Intelligence - Risk Scoring Module

Version: 1.0.0

Relative engineering inspection prioritization based on
structural energy performance and operational anomaly risk.

Risk scores are not calibrated failure probabilities.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd


MODULE_VERSION = "1.0.0"

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RISK_FINAL_DIR = (
    PROJECT_ROOT / "data" / "processed" / "risk_final"
)

RISK_REPORT_DIR = (
    PROJECT_ROOT / "reports" / "risk_scoring"
)

METHODOLOGY_PATH = (
    RISK_REPORT_DIR / "final_risk_methodology.json"
)

STRUCTURAL_GROUP = "Structural Energy Performance"

OPERATIONAL_GROUP = "Operational Anomaly Risk"

def load_risk_methodology(path=None):

    path = Path(path) if path is not None else METHODOLOGY_PATH

    if not path.is_file():
        raise FileNotFoundError(
            f"Risk methodology not found: {path}"
        )

    with open(path, encoding="utf-8") as file:
        methodology = json.load(file)

    required_configs = {
        "indicator_selection",
        "normalization",
        "scoring",
        "classification",
        "recommendations"
    }

    if methodology.get("module_version") != MODULE_VERSION:
        raise ValueError("Incompatible risk methodology version.")

    if not required_configs.issubset(
        methodology.get("configurations", {})
    ):
        raise ValueError("Incomplete risk methodology.")

    return methodology


def load_risk_inventory(path=None):

    path = (
        Path(path)
        if path is not None
        else RISK_FINAL_DIR / "building_risk_inventory.parquet"
    )

    dataframe = pd.read_parquet(path)

    required_columns = {
        "building_id",
        "site_id",
        "composite_risk_score",
        "inspection_priority",
        "risk_assessment_status",
        "engineering_recommendations"
    }

    missing = required_columns - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"Missing inventory columns: {sorted(missing)}"
        )

    if not dataframe["building_id"].is_unique:
        raise ValueError("Duplicate building identifiers.")

    return dataframe


def load_risk_scores(path=None):

    path = (
        Path(path)
        if path is not None
        else RISK_FINAL_DIR / "building_risk_scores.parquet"
    )

    dataframe = load_risk_inventory(path)

    if dataframe["composite_risk_score"].isna().any():
        raise ValueError("Scored dataset contains missing scores.")

    return dataframe


def load_inspection_action_plan(path=None):

    path = (
        Path(path)
        if path is not None
        else RISK_FINAL_DIR / "inspection_action_plan.parquet"
    )

    return pd.read_parquet(path)


def load_data_quality_action_plan(path=None):

    path = (
        Path(path)
        if path is not None
        else RISK_FINAL_DIR / "data_quality_action_plan.parquet"
    )

    return pd.read_parquet(path)


def load_site_risk_summary(path=None):

    path = (
        Path(path)
        if path is not None
        else RISK_FINAL_DIR / "site_risk_summary.parquet"
    )

    return pd.read_parquet(path)

def calculate_weighted_group_score(
    dataframe,
    indicators,
    indicator_weights,
    readiness_mask
):

    weighted_sum = pd.Series(
        0.0,
        index=dataframe.index
    )

    available_weight_sum = pd.Series(
        0.0,
        index=dataframe.index
    )


    for indicator in indicators:

        score_column = f"{indicator}_normalized"

        weight = indicator_weights[indicator]

        scores = dataframe[score_column]

        weighted_sum += (
            scores.fillna(0) * weight
        )

        available_weight_sum += (
            scores.notna().astype(float)
            * weight
        )


    group_score = (

        weighted_sum

        / available_weight_sum.where(
            available_weight_sum.gt(0)
        )

    ).where(readiness_mask)


    return group_score, available_weight_sum

def classify_inspection_priority(
    scores,
    assessment_status,
    thresholds
):

    conditions = [

        scores.isna()
        & assessment_status.eq("Not Evaluated"),

        scores.isna(),

        scores.ge(
            thresholds["critical_threshold"]
        ),

        scores.ge(
            thresholds["high_threshold"]
        ),

        scores.ge(
            thresholds["moderate_threshold"]
        )

    ]


    classifications = [

        "Not Evaluated",

        "Insufficient Data",

        "Critical",

        "High",

        "Moderate"

    ]


    return pd.Series(

        np.select(
            conditions,
            classifications,
            default="Low"
        ),

        index=scores.index

    )

def generate_building_recommendations(
    row,
    indicators,
    recommendation_rules,
    top_n=3
):

    result = {

        "primary_risk_driver": None,
        "secondary_risk_driver": None,
        "tertiary_risk_driver": None,

        "primary_risk_indicator": None,
        "secondary_risk_indicator": None,
        "tertiary_risk_indicator": None,

        "primary_risk_contribution": np.nan,
        "secondary_risk_contribution": np.nan,
        "tertiary_risk_contribution": np.nan,

        "primary_driver_share_pct": np.nan,
        "top_3_driver_share_pct": np.nan,

        "dominant_risk_group": None,
        "identified_risk_driver_count": 0,

        "engineering_recommendations": None,
        "assessment_limitation": None
    }


    # Handle unscored buildings
    if pd.isna(row["composite_risk_score"]):

        if row["risk_assessment_status"] == "Not Evaluated":

            result["engineering_recommendations"] = (
                "Review meter availability, historical "
                "consumption coverage and anomaly evaluation "
                "eligibility before assigning risk priority."
            )

        else:

            result["engineering_recommendations"] = (
                "Complete missing structural or operational "
                "risk indicators before calculating a "
                "composite inspection risk score."
            )

        result["assessment_limitation"] = (
            row["risk_assessment_status"]
        )

        return result


    # Collect positive risk contributions
    contributions = []

    for indicator in indicators:

        contribution = row[
            f"{indicator}_risk_contribution"
        ]

        if pd.notna(contribution) and contribution > 0:

            contributions.append({

                "indicator": indicator,

                "driver": recommendation_rules[
                    indicator
                ]["driver"],

                "contribution": float(contribution),

                "recommendation": recommendation_rules[
                    indicator
                ]["recommendation"]
            })


    # Rank risk contributions
    contributions = sorted(

        contributions,

        key=lambda item: (
            -item["contribution"],
            item["indicator"]
        )

    )


    top_drivers = contributions[:top_n]

    result["identified_risk_driver_count"] = len(
        contributions
    )


    # Assign dominant risk group
    structural = row["structural_risk_contribution"]

    operational = row["operational_risk_contribution"]


    if np.isclose(structural, operational):

        result["dominant_risk_group"] = "Balanced"

    elif structural > operational:

        result["dominant_risk_group"] = (
            "Structural Energy Performance"
        )

    else:

        result["dominant_risk_group"] = (
            "Operational Anomaly Risk"
        )


    # Assign top risk drivers
    driver_positions = [
        "primary",
        "secondary",
        "tertiary"
    ]


    for position, driver in zip(
        driver_positions,
        top_drivers
    ):

        result[f"{position}_risk_driver"] = (
            driver["driver"]
        )

        result[f"{position}_risk_indicator"] = (
            driver["indicator"]
        )

        result[f"{position}_risk_contribution"] = (
            driver["contribution"]
        )


    # Calculate relative contribution shares
    composite_score = row["composite_risk_score"]


    if composite_score > 0 and top_drivers:

        result["primary_driver_share_pct"] = (

            top_drivers[0]["contribution"]

            / composite_score * 100

        )

        result["top_3_driver_share_pct"] = (

            sum(
                item["contribution"]
                for item in top_drivers
            )

            / composite_score * 100

        )


    # Generate priority-specific recommendations
    recommendations = [
        row["general_inspection_action"]
    ]


    for driver in top_drivers:

        recommendations.append(
            driver["recommendation"]
        )


    if not top_drivers:

        recommendations.append(
            "Continue routine monitoring. No positive "
            "risk contribution was identified."
        )


    # Record assessment limitations
    limitations = []


    if row["risk_assessment_status"] == "Partial Assessment":

        limitations.append(
            "Incomplete risk indicator coverage"
        )


    confidence = row["calibration_confidence"]

    if pd.notna(confidence) and str(confidence) == "Low":

        limitations.append(
            "Low anomaly calibration confidence"
        )


    low_support = row["critical_threshold_low_support"]

    if pd.notna(low_support) and bool(low_support):

        limitations.append(
            "Limited critical threshold support"
        )


    if limitations:

        recommendations.append(
            "Verify assessment limitations before "
            "confirming engineering actions."
        )


    result["assessment_limitation"] = (

        "; ".join(limitations)

        if limitations

        else "No additional flagged limitation"

    )


    result["engineering_recommendations"] = (
        " | ".join(recommendations)
    )


    return result

def normalize_risk_indicators(
    dataframe,
    methodology=None
):

    if methodology is None:
        methodology = load_risk_methodology()

    parameters = methodology[
        "configurations"
    ]["normalization"]["parameters"]

    result = dataframe.copy()

    required_columns = {
        "risk_scoring_eligible",
        *[parameter["indicator"] for parameter in parameters]
    }

    missing = required_columns - set(result.columns)

    if missing:
        raise ValueError(
            f"Missing normalization inputs: {sorted(missing)}"
        )

    eligible = (
        result["risk_scoring_eligible"]
        .eq(True)
        .fillna(False)
        .astype(bool)
    )

    for parameter in parameters:

        indicator = parameter["indicator"]

        lower = float(parameter["lower_bound"])
        upper = float(parameter["upper_bound"])

        if not (
            np.isfinite(lower)
            and np.isfinite(upper)
            and upper > lower
        ):
            raise ValueError(
                f"Invalid normalization bounds: {indicator}"
            )

        values = pd.to_numeric(
            result[indicator],
            errors="raise"
        ).astype(float)

        values = values.where(
            np.isfinite(values)
        )

        normalized = (
            (values - lower)
            / (upper - lower)
            * 100.0
        ).clip(0.0, 100.0)

        result[
            parameter["normalized_column"]
        ] = normalized.where(eligible)

    normalized_columns = [
        parameter["normalized_column"]
        for parameter in parameters
    ]

    structural_columns = [
        parameter["normalized_column"]
        for parameter in parameters
        if parameter["risk_group"] == STRUCTURAL_GROUP
    ]

    operational_columns = [
        parameter["normalized_column"]
        for parameter in parameters
        if parameter["risk_group"] == OPERATIONAL_GROUP
    ]

    result["available_normalized_indicator_count"] = (
        result[normalized_columns].notna().sum(axis=1)
    )

    result["normalized_indicator_coverage_pct"] = (
        result["available_normalized_indicator_count"]
        / len(normalized_columns)
        * 100
    )

    result["available_structural_score_count"] = (
        result[structural_columns].notna().sum(axis=1)
    )

    result["available_operational_score_count"] = (
        result[operational_columns].notna().sum(axis=1)
    )

    return result

def calculate_risk_scores(
    dataframe,
    methodology=None
):

    if methodology is None:
        methodology = load_risk_methodology()

    configurations = methodology["configurations"]

    scoring = configurations["scoring"]

    parameters = configurations[
        "normalization"
    ]["parameters"]

    indicator_weights = scoring["indicator_weights"]

    group_weights = scoring["group_weights"]

    result = normalize_risk_indicators(
        dataframe,
        methodology
    )

    indicators = [
        parameter["indicator"]
        for parameter in parameters
    ]

    structural_indicators = [
        parameter["indicator"]
        for parameter in parameters
        if parameter["risk_group"] == STRUCTURAL_GROUP
    ]

    operational_indicators = [
        parameter["indicator"]
        for parameter in parameters
        if parameter["risk_group"] == OPERATIONAL_GROUP
    ]

    eligible = (
        result["risk_scoring_eligible"]
        .eq(True)
        .fillna(False)
        .astype(bool)
    )

    structural_ready = (
        eligible
        & result["available_structural_score_count"].ge(
            scoring["minimum_structural_indicators"]
        )
    )

    operational_ready = (
        eligible
        & result["available_operational_score_count"].ge(
            scoring["minimum_operational_indicators"]
        )
    )

    composite_ready = (
        structural_ready & operational_ready
    )

    result["structural_scoring_ready"] = structural_ready

    result["operational_scoring_ready"] = operational_ready

    result["composite_scoring_ready"] = composite_ready

    complete = (
        result["available_normalized_indicator_count"]
        .eq(len(indicators))
    )

    result["risk_assessment_status"] = np.select(

        [
            ~eligible,
            ~composite_ready,
            complete
        ],

        [
            "Not Evaluated",
            "Insufficient Data",
            "Complete Assessment"
        ],

        default="Partial Assessment"

    )

    structural_scores, structural_available_weight = (
        calculate_weighted_group_score(
            result,
            structural_indicators,
            indicator_weights,
            structural_ready
        )
    )

    operational_scores, operational_available_weight = (
        calculate_weighted_group_score(
            result,
            operational_indicators,
            indicator_weights,
            operational_ready
        )
    )

    result["structural_risk_score"] = structural_scores

    result["operational_risk_score"] = operational_scores

    result["structural_risk_contribution"] = (
        structural_scores
        * group_weights[STRUCTURAL_GROUP]
    )

    result["operational_risk_contribution"] = (
        operational_scores
        * group_weights[OPERATIONAL_GROUP]
    )

    result["composite_risk_score"] = (

        result["structural_risk_contribution"]

        + result["operational_risk_contribution"]

    ).where(composite_ready)

    result["available_risk_weight_pct"] = (

        structural_available_weight

        + operational_available_weight

    ) * 100

    effective_weight_columns = []

    contribution_columns = []

    for parameter in parameters:

        indicator = parameter["indicator"]

        group = parameter["risk_group"]

        normalized_column = parameter["normalized_column"]

        if group == STRUCTURAL_GROUP:

            available_weight = structural_available_weight

        else:

            available_weight = operational_available_weight

        effective_weight = (

            indicator_weights[indicator]

            / available_weight.where(
                available_weight.gt(0)
            )

            * group_weights[group]

        )

        effective_weight = effective_weight.where(
            result[normalized_column].notna(),
            0.0
        ).where(composite_ready)

        weight_column = f"{indicator}_effective_weight"

        contribution_column = (
            f"{indicator}_risk_contribution"
        )

        result[weight_column] = effective_weight

        result[contribution_column] = (

            result[normalized_column]

            * effective_weight

        ).where(composite_ready)

        effective_weight_columns.append(weight_column)

        contribution_columns.append(contribution_column)

    result["total_effective_risk_weight"] = (
        result[effective_weight_columns]
        .sum(axis=1, min_count=1)
    )

    result["total_indicator_risk_contribution"] = (
        result[contribution_columns]
        .sum(axis=1, min_count=1)
    )


    # Preserve composite risk contribution missingness
    composite_available = (
        result["composite_risk_score"].notna()
    )

    for contribution_column in [
        "structural_risk_contribution",
        "operational_risk_contribution"
    ]:
        result[contribution_column] = (
            result[contribution_column]
            .where(composite_available)
        )

    return result

def assess_building_risk(
    dataframe,
    methodology=None
):

    if methodology is None:
        methodology = load_risk_methodology()

    if dataframe.empty:
        raise ValueError("Risk assessment input is empty.")

    required_columns = {
        "building_id",
        "site_id",
        "primaryspaceusage",
        "calibration_confidence",
        "critical_threshold_low_support"
    }

    missing = required_columns - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"Missing assessment inputs: {sorted(missing)}"
        )

    if not dataframe["building_id"].is_unique:
        raise ValueError("Duplicate building identifiers.")

    if dataframe["building_id"].isna().any():
        raise ValueError("Missing building identifiers.")

    configurations = methodology["configurations"]

    classification = configurations["classification"]

    recommendations = configurations["recommendations"]

    indicators = [
        parameter["indicator"]
        for parameter in configurations[
            "normalization"
        ]["parameters"]
    ]

    result = calculate_risk_scores(
        dataframe,
        methodology
    )

    result["inspection_priority"] = (
        classify_inspection_priority(
            result["composite_risk_score"],
            result["risk_assessment_status"],
            classification["thresholds"]
        )
    )

    result["inspection_priority_order"] = (
        result["inspection_priority"]
        .map(classification["priority_order"])
        .astype("Int64")
    )

    result["general_inspection_action"] = (
        result["inspection_priority"]
        .map(classification["priority_actions"])
    )

    result["priority_inspection_flag"] = (
        result["inspection_priority"]
        .isin(classification["priority_inspection_classes"])
    )

    scored = result["composite_risk_score"].notna()

    result["data_review_required"] = ~scored

    result["confidence_review_required"] = (

        scored

        & (

            result["risk_assessment_status"]
            .eq("Partial Assessment")

            | result["calibration_confidence"]
            .eq("Low")
            .fillna(False)

            | result["critical_threshold_low_support"]
            .astype("boolean")
            .fillna(False)

        )

    )

    result["global_risk_rank"] = (
        result["composite_risk_score"]
        .rank(method="min", ascending=False)
        .astype("Int64")
    )

    result["site_risk_rank"] = (
        result.groupby("site_id")["composite_risk_score"]
        .rank(method="min", ascending=False)
        .astype("Int64")
    )

    result["usage_risk_rank"] = (
        result.groupby("primaryspaceusage")[
            "composite_risk_score"
        ]
        .rank(method="min", ascending=False)
        .astype("Int64")
    )

    result["risk_percentile"] = (
        result["composite_risk_score"]
        .rank(method="average", pct=True)
        * 100
    )

    recommendation_records = [

        generate_building_recommendations(

            row,

            indicators,

            recommendations["engineering_rules"],

            top_n=recommendations["top_risk_driver_count"]

        )

        for _, row in result.iterrows()

    ]

    recommendation_df = pd.DataFrame(
        recommendation_records,
        index=result.index
    )

    # Replace previously calculated recommendation columns
    for column in recommendation_df.columns:

        result[column] = recommendation_df[column]

    normalized_columns = [
        f"{indicator}_normalized"
        for indicator in indicators
    ]

    result["missing_risk_indicators"] = [

        ", ".join(

            indicator

            for indicator, available in zip(
                indicators,
                availability
            )

            if not available

        )

        for availability in result[
            normalized_columns
        ].notna().to_numpy()

    ]

    return result.sort_values(

        [
            "composite_risk_score",
            "operational_risk_score",
            "structural_risk_score",
            "building_id"
        ],

        ascending=[False, False, False, True],

        na_position="last"

    ).reset_index(drop=True)


def get_module_info():

    methodology = load_risk_methodology()

    configurations = methodology["configurations"]

    return {

        "module_name": "risk_scoring",

        "version": MODULE_VERSION,

        "project_name": methodology["project_name"],

        "assessment_type": methodology["assessment_type"],

        "indicator_count": len(
            configurations["normalization"]["parameters"]
        ),

        "group_weights": configurations[
            "scoring"
        ]["group_weights"],

        "priority_thresholds": configurations[
            "classification"
        ]["thresholds"],

        "validated_failure_probability": False,

        "retrospective_assessment": True

    }
