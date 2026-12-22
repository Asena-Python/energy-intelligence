"""Building-level energy performance and engineering assessment."""

import numpy as np
import pandas as pd

from app.risk_service import get_filtered_risk_inventory
from app.performance_service import get_filtered_performance


# ============================================================
# BUILDING DETAIL CONFIGURATION
# ============================================================

IDENTITY_COLUMNS = (
    "building_id",
    "site_id",
    "primaryspaceusage",
)

PERFORMANCE_COLUMNS = (
    "floor_area_sqm",
    "adjusted_annual_eui",
    "category_median_eui",
    "eui_ratio",
    "base_load_ratio_pct",
    "peak_power_kw",
    "load_factor_pct",
    "electricity_completeness_pct",
)

SHARED_NUMERIC_COLUMNS = {
    "composite_risk_score": "composite_risk_score",
    "anomaly_rate_pct": "anomaly_rate_pct",
    "critical_rate_pct": "critical_rate_pct",
    "test_coverage_pct": "test_coverage_pct",
    "eda_eui_ratio": "eui_ratio",
    "eda_electricity_completeness_pct":
        "electricity_completeness_pct",
}

TOLERANCE = 1e-6


# ============================================================
# SOURCE VALIDATION
# ============================================================

def validate_building_detail_source(
    data,
    required_columns,
    source_name,
):
    """Validate source schema and building identifiers."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            f"{source_name}: Expected a pandas DataFrame."
        )

    missing_columns = (
        set(required_columns) - set(data.columns)
    )

    if missing_columns:
        raise ValueError(
            f"{source_name}: Missing columns: "
            f"{sorted(missing_columns)}"
        )

    if not data.columns.is_unique:
        raise ValueError(
            f"{source_name}: Duplicate column names."
        )

    if data["building_id"].isna().any():
        raise ValueError(
            f"{source_name}: Missing building identifiers."
        )

    if not data["building_id"].is_unique:
        raise ValueError(
            f"{source_name}: Duplicate building identifiers."
        )

    if data["building_id"].astype(str).str.strip().eq("").any():
        raise ValueError(
            f"{source_name}: Empty building identifiers."
        )


# ============================================================
# BUILDING DETAIL INVENTORY
# ============================================================

def get_building_detail_inventory(building_ids=None):
    """Integrate existing risk and energy performance records."""

    risk = get_filtered_risk_inventory(building_ids)

    performance = get_filtered_performance(building_ids)

    risk_required = (
        *IDENTITY_COLUMNS,
        "inspection_priority",
        *SHARED_NUMERIC_COLUMNS.keys(),
    )

    performance_required = (
        *IDENTITY_COLUMNS,
        *PERFORMANCE_COLUMNS,
        "inspection_priority",
        *SHARED_NUMERIC_COLUMNS.values(),
    )

    validate_building_detail_source(
        risk,
        risk_required,
        "Risk inventory",
    )

    validate_building_detail_source(
        performance,
        performance_required,
        "Performance inventory",
    )

    risk_indexed = (
        risk.set_index("building_id").sort_index()
    )

    performance_indexed = (
        performance.set_index("building_id").sort_index()
    )

    if not risk_indexed.index.equals(
        performance_indexed.index
    ):
        raise ValueError(
            "Risk and performance building identifiers "
            "do not match."
        )

    # Validate shared building attributes.

    for column in (
        "site_id",
        "primaryspaceusage",
        "inspection_priority",
    ):

        matches = risk_indexed[column].eq(
            performance_indexed[column]
        ).fillna(False)

        if not matches.all():
            raise ValueError(
                f"Building detail source mismatch: {column}"
            )

    # Validate shared numeric indicators.

    for risk_column, performance_column in (
        SHARED_NUMERIC_COLUMNS.items()
    ):

        risk_values = risk_indexed[
            risk_column
        ].to_numpy(
            dtype=float,
            na_value=np.nan,
        )

        performance_values = performance_indexed[
            performance_column
        ].to_numpy(
            dtype=float,
            na_value=np.nan,
        )

        if not np.allclose(
            risk_values,
            performance_values,
            atol=TOLERANCE,
            rtol=0,
            equal_nan=True,
        ):
            raise ValueError(
                "Building detail indicator mismatch: "
                f"{risk_column}"
            )

    overlapping_columns = (
        set(PERFORMANCE_COLUMNS)
        .intersection(risk.columns)
    )

    if overlapping_columns:
        raise ValueError(
            "Unexpected overlapping performance columns: "
            f"{sorted(overlapping_columns)}"
        )

    # Preserve all existing risk fields and append
    # physical energy performance indicators.

    detail = risk.merge(
        performance[
            ["building_id", *PERFORMANCE_COLUMNS]
        ],
        on="building_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if len(detail) != len(risk):
        raise ValueError(
            "Building inventory changed during integration."
        )

    return detail.reset_index(drop=True)


# ============================================================
# SINGLE BUILDING RECORD
# ============================================================

def get_building_detail_record(inventory, building_id):
    """Return one building record within the selected inventory."""

    if not isinstance(building_id, str):
        raise TypeError("Building identifier must be a string.")

    if not building_id.strip():
        raise ValueError("Building identifier cannot be empty.")

    validate_building_detail_source(
        inventory,
        IDENTITY_COLUMNS,
        "Building detail inventory",
    )

    selected = inventory.loc[
        inventory["building_id"].eq(building_id)
    ]

    if selected.empty:
        raise ValueError(
            f"Building not found in selected inventory: "
            f"{building_id}"
        )

    return selected.iloc[0].copy()


# ============================================================
# BUILDING PROFILE
# ============================================================

PROFILE_COLUMNS = (
    "building_id",
    "site_id",
    "primaryspaceusage",
    "floor_area_sqm",
    "electricity_completeness_pct",
    "test_evaluation_available",
    "evaluation_status",
    "test_coverage_pct",
    "risk_scoring_eligible",
    "risk_assessment_status",
    "inspection_priority",
    "eda_data_quality_category",
)


def get_building_profile(inventory, building_id):
    """Return building identity and historical assessment metadata."""

    missing_columns = (
        set(PROFILE_COLUMNS) - set(inventory.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing building profile columns: "
            f"{sorted(missing_columns)}"
        )

    record = get_building_detail_record(
        inventory,
        building_id,
    )

    profile = {}

    for column in PROFILE_COLUMNS:

        value = record[column]

        if pd.isna(value):
            profile[column] = None

        elif isinstance(value, np.generic):
            profile[column] = value.item()

        else:
            profile[column] = value

    return profile


# ============================================================
# BUILDING ENERGY PERFORMANCE SUMMARY
# ============================================================

ENERGY_SUMMARY_COLUMNS = (
    "adjusted_annual_eui",
    "category_median_eui",
    "eui_ratio",
    "base_load_ratio_pct",
    "eda_base_load_excess_pp",
    "peak_power_kw",
    "eda_peak_to_p99_ratio",
    "load_factor_pct",
    "electricity_completeness_pct",
)


def get_building_energy_summary(inventory, building_id):
    """Return historical building energy performance indicators."""

    record = get_building_detail_record(
        inventory,
        building_id,
    )

    missing_columns = (
        set(ENERGY_SUMMARY_COLUMNS) - set(record.index)
    )

    if missing_columns:
        raise ValueError(
            f"Missing energy performance columns: "
            f"{sorted(missing_columns)}"
        )

    summary = {
        "building_id": building_id,
    }

    for column in ENERGY_SUMMARY_COLUMNS:

        value = record[column]

        if pd.isna(value):
            summary[column] = None
            continue

        numeric_value = float(value)

        if not np.isfinite(numeric_value):
            raise ValueError(
                f"Non-finite energy indicator: {column}"
            )

        summary[column] = numeric_value

    # Compare the building EUI with its existing
    # category benchmark.

    eui_ratio = summary["eui_ratio"]

    summary["eui_deviation_pct"] = (
        (eui_ratio - 1.0) * 100
        if eui_ratio is not None
        else None
    )

    if eui_ratio is None:

        benchmark_status = "Unavailable"

    elif np.isclose(
        eui_ratio,
        1.0,
        atol=TOLERANCE,
        rtol=0,
    ):

        benchmark_status = "At Benchmark"

    elif eui_ratio > 1.0:

        benchmark_status = "Above Benchmark"

    else:

        benchmark_status = "Below Benchmark"

    summary["eui_benchmark_status"] = benchmark_status

    # Report indicator availability without
    # imputing missing physical measurements.

    available_count = sum(
        summary[column] is not None
        for column in ENERGY_SUMMARY_COLUMNS
    )

    total_count = len(ENERGY_SUMMARY_COLUMNS)

    summary["available_energy_indicators"] = (
        available_count
    )

    summary["total_energy_indicators"] = total_count

    summary["energy_indicator_coverage_pct"] = (
        available_count / total_count * 100
    )

    summary["missing_energy_indicators"] = [
        column
        for column in ENERGY_SUMMARY_COLUMNS
        if summary[column] is None
    ]

    return summary


# ============================================================
# BUILDING ASSESSMENT AND DATA QUALITY SUMMARY
# ============================================================

ASSESSMENT_COLUMNS = (
    "composite_risk_score",
    "structural_risk_score",
    "operational_risk_score",
    "structural_risk_contribution",
    "operational_risk_contribution",
    "global_risk_rank",
    "site_risk_rank",
    "usage_risk_rank",
    "risk_percentile",
    "inspection_priority",
    "risk_assessment_status",
    "risk_scoring_eligible",
    "composite_scoring_ready",
    "available_risk_indicator_count",
    "risk_indicator_coverage_pct",
    "available_normalized_indicator_count",
    "normalized_indicator_coverage_pct",
    "available_risk_weight_pct",
    "test_evaluation_available",
    "evaluation_status",
    "test_coverage_pct",
    "calibration_confidence",
    "critical_threshold_low_support",
    "eda_data_quality_category",
    "eda_electricity_completeness_pct",
    "eda_indicator_coverage_pct",
    "priority_inspection_flag",
    "data_review_required",
    "confidence_review_required",
    "assessment_limitation",
    "missing_risk_indicators",
)


def get_building_assessment_summary(inventory, building_id):
    """Return historical risk assessment and data quality information."""

    record = get_building_detail_record(
        inventory,
        building_id,
    )

    missing_columns = (
        set(ASSESSMENT_COLUMNS) - set(record.index)
    )

    if missing_columns:
        raise ValueError(
            f"Missing assessment columns: "
            f"{sorted(missing_columns)}"
        )

    summary = {
        "building_id": building_id,
    }

    for column in ASSESSMENT_COLUMNS:

        value = record[column]

        if pd.isna(value):

            summary[column] = None

        elif isinstance(value, np.generic):

            summary[column] = value.item()

        else:

            summary[column] = value

    score = summary["composite_risk_score"]

    summary["risk_score_available"] = (
        score is not None
    )

    if score is not None:

        if not np.isfinite(score) or not 0 <= score <= 100:

            raise ValueError(
                "Invalid composite risk score."
            )

        contributions = [
            summary["structural_risk_contribution"],
            summary["operational_risk_contribution"],
        ]

        if any(value is None for value in contributions):

            raise ValueError(
                "Missing risk contribution for scored building."
            )

        if any(
            not np.isfinite(value) or value < 0
            for value in contributions
        ):

            raise ValueError(
                "Invalid risk contribution."
            )

        if not np.isclose(
            sum(contributions),
            score,
            atol=TOLERANCE,
            rtol=0,
        ):

            raise ValueError(
                "Risk contributions do not reconcile."
            )

    if score is not None and score > 0:

        summary["structural_risk_share_pct"] = (
            summary["structural_risk_contribution"]
            / score * 100
        )

        summary["operational_risk_share_pct"] = (
            summary["operational_risk_contribution"]
            / score * 100
        )

    else:

        summary["structural_risk_share_pct"] = None

        summary["operational_risk_share_pct"] = None

    summary["total_risk_indicators"] = 7

    summary["missing_risk_indicator_count"] = (
        7 - summary["available_risk_indicator_count"]
    )

    summary["assessment_scope"] = (
        "Historical Risk Assessment"
    )

    return summary


# ============================================================
# INTEGRATED BUILDING DETAIL SERVICE
# ============================================================

def get_building_detail(inventory, building_id):
    """Assemble historical building-level analytics."""

    record = get_building_detail_record(
        inventory,
        building_id,
    )

    selected = inventory.loc[
        inventory["building_id"].eq(building_id)
    ].copy()

    profile = get_building_profile(
        selected,
        building_id,
    )

    energy = get_building_energy_summary(
        selected,
        building_id,
    )

    assessment = get_building_assessment_summary(
        selected,
        building_id,
    )

    required_anomaly_columns = (
        "anomaly_rate_pct",
        "critical_rate_pct",
        "max_event_duration_hours",
        "absolute_deviation_to_consumption_pct",
    )

    missing_columns = (
        set(required_anomaly_columns) - set(record.index)
    )

    if missing_columns:
        raise ValueError(
            f"Missing anomaly summary columns: "
            f"{sorted(missing_columns)}"
        )

    anomaly = {
        "building_id": building_id,
    }

    for column in required_anomaly_columns:

        value = record[column]

        if pd.isna(value):

            anomaly[column] = None

        else:

            numeric_value = float(value)

            if not np.isfinite(numeric_value):

                raise ValueError(
                    f"Invalid anomaly indicator: {column}"
                )

            anomaly[column] = numeric_value

    anomaly["test_evaluation_available"] = (
        assessment["test_evaluation_available"]
    )

    anomaly["test_coverage_pct"] = (
        assessment["test_coverage_pct"]
    )

    anomaly["assessment_scope"] = (
        "Historical Test Period"
    )

    kpis = {
        "composite_risk_score":
            assessment["composite_risk_score"],

        "inspection_priority":
            assessment["inspection_priority"],

        "adjusted_annual_eui":
            energy["adjusted_annual_eui"],

        "anomaly_rate_pct":
            anomaly["anomaly_rate_pct"],
    }

    return {
        "building_id": building_id,
        "profile": profile,
        "energy": energy,
        "assessment": assessment,
        "anomaly": anomaly,
        "kpis": kpis,
    }
