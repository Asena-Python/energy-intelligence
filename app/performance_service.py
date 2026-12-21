from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


# ========================================================
# DATA SOURCE CONFIGURATION
# ========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EDA_PATH = (
    PROJECT_ROOT
    / "reports/eda/building_inspection_summary.csv"
)

ANOMALY_PATH = (
    PROJECT_ROOT
    / "data/processed/anomaly_final"
    / "building_anomaly_metrics.parquet"
)

RISK_PATH = (
    PROJECT_ROOT
    / "data/processed/risk_final"
    / "building_risk_inventory.parquet"
)


EDA_COLUMNS = [
    "building_id",
    "site_id",
    "primaryspaceusage",
    "floor_area_sqm",
    "adjusted_annual_eui",
    "category_median_eui",
    "eui_ratio",
    "base_load_ratio_pct",
    "peak_power_kw",
    "load_factor_pct",
    "electricity_completeness_pct"
]

ANOMALY_COLUMNS = [
    "building_id",
    "anomaly_rate_pct",
    "critical_rate_pct",
    "test_coverage_pct"
]

RISK_COLUMNS = [
    "building_id",
    "composite_risk_score",
    "inspection_priority"
]


PERFORMANCE_INDICATORS = {
    "adjusted_annual_eui": "Annual EUI (kWh/m²/year)",
    "eui_ratio": "EUI Benchmark Ratio",
    "base_load_ratio_pct": "Base Load Ratio (%)",
    "peak_power_kw": "Peak Demand (kW)",
    "load_factor_pct": "Load Factor (%)",
    "anomaly_rate_pct": "Anomaly Rate (%)",
    "critical_rate_pct": "Critical Anomaly Rate (%)",
    "composite_risk_score": "Composite Risk Score"
}


# ========================================================
# SOURCE VALIDATION
# ========================================================

def validate_source(data, required_columns, source_name):

    missing_columns = (
        set(required_columns) - set(data.columns)
    )

    if missing_columns:
        raise ValueError(
            f"{source_name}: Missing columns: "
            f"{sorted(missing_columns)}"
        )

    if data["building_id"].isna().any():
        raise ValueError(
            f"{source_name}: Null building identifiers."
        )

    if not data["building_id"].is_unique:
        raise ValueError(
            f"{source_name}: Duplicate building identifiers."
        )


# ========================================================
# LOAD AND INTEGRATE PERFORMANCE DATA
# ========================================================

@st.cache_data(show_spinner=False)
def load_building_performance():

    eda = pd.read_csv(EDA_PATH)

    anomaly = pd.read_parquet(ANOMALY_PATH)

    risk = pd.read_parquet(RISK_PATH)

    validate_source(
        eda,
        EDA_COLUMNS,
        "EDA"
    )

    validate_source(
        anomaly,
        ANOMALY_COLUMNS,
        "Anomaly"
    )

    validate_source(
        risk,
        RISK_COLUMNS,
        "Risk"
    )

    eda_ids = set(eda["building_id"])

    if not set(anomaly["building_id"]).issubset(eda_ids):
        raise ValueError(
            "Unmatched anomaly building identifiers."
        )

    if set(risk["building_id"]) != eda_ids:
        raise ValueError(
            "Risk and EDA inventories do not match."
        )

    performance = (
        eda[EDA_COLUMNS]
        .merge(
            anomaly[ANOMALY_COLUMNS],
            on="building_id",
            how="left",
            validate="one_to_one"
        )
        .merge(
            risk[RISK_COLUMNS],
            on="building_id",
            how="left",
            validate="one_to_one"
        )
    )

    if len(performance) != len(eda):
        raise ValueError(
            "Building inventory changed during integration."
        )

    numeric_columns = [
        column
        for column in performance.columns
        if column not in [
            "building_id",
            "site_id",
            "primaryspaceusage",
            "inspection_priority"
        ]
    ]

    for column in numeric_columns:

        performance[column] = (
            pd.to_numeric(
                performance[column],
                errors="coerce"
            )
            .replace(
                [np.inf, -np.inf],
                np.nan
            )
        )

    return (
        performance
        .sort_values(
            ["site_id", "building_id"]
        )
        .reset_index(drop=True)
    )


# ========================================================
# FILTER BUILDING PERFORMANCE
# ========================================================

def get_filtered_performance(building_ids=None):

    performance = load_building_performance()

    if building_ids is not None:

        performance = performance.loc[
            performance["building_id"].isin(
                building_ids
            )
        ]

    return performance.copy().reset_index(drop=True)


# ========================================================
# PERFORMANCE INDICATOR COVERAGE
# ========================================================

def calculate_performance_coverage(data):

    total_buildings = len(data)

    records = []

    for column, label in PERFORMANCE_INDICATORS.items():

        available = int(
            data[column].notna().sum()
        )

        missing = total_buildings - available

        coverage = (
            available / total_buildings * 100
            if total_buildings > 0
            else None
        )

        records.append({
            "indicator": column,
            "indicator_label": label,
            "total_buildings": total_buildings,
            "available_buildings": available,
            "missing_buildings": missing,
            "coverage_pct": coverage
        })

    return pd.DataFrame(records)


# ========================================================
# BUILDING PERFORMANCE SUMMARY
# ========================================================

def calculate_performance_summary(data):

    summary = {
        "total_buildings": len(data),
        "total_sites": data["site_id"].nunique(),
        "building_types": (
            data["primaryspaceusage"].nunique()
        )
    }

    for column in PERFORMANCE_INDICATORS:

        valid_values = data[column].dropna()

        summary[column] = {
            "available_buildings": len(valid_values),

            "median": (
                float(valid_values.median())
                if not valid_values.empty
                else None
            ),

            "mean": (
                float(valid_values.mean())
                if not valid_values.empty
                else None
            ),

            "minimum": (
                float(valid_values.min())
                if not valid_values.empty
                else None
            ),

            "maximum": (
                float(valid_values.max())
                if not valid_values.empty
                else None
            )
        }

    return summary


# ========================================================
# BUILDING PERFORMANCE RANKING
# ========================================================

def get_performance_ranking(
    data,
    indicator,
    ascending=False,
    limit=20
):

    if indicator not in PERFORMANCE_INDICATORS:
        raise ValueError(
            f"Unsupported indicator: {indicator}"
        )

    if not isinstance(limit, int) or limit <= 0:
        raise ValueError(
            "Ranking limit must be a positive integer."
        )

    ranking = (
        data
        .dropna(subset=[indicator])
        .sort_values(
            [indicator, "building_id"],
            ascending=[ascending, True]
        )
        .head(limit)
        .copy()
        .reset_index(drop=True)
    )

    ranking.insert(
        0,
        "comparison_rank",
        range(1, len(ranking) + 1)
    )

    return ranking