"""
Energy Intelligence
Dashboard Data Loading Module
"""

from pathlib import Path

import pandas as pd
import streamlit as st


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

RISK_DATA_DIR = PROCESSED_DATA_DIR / "risk_final"

ANOMALY_DATA_DIR = PROCESSED_DATA_DIR / "anomaly_final"

BUILDING_INVENTORY_PATH = (
    RISK_DATA_DIR / "building_risk_inventory.parquet"
)

ANOMALY_METRICS_PATH = (
    ANOMALY_DATA_DIR / "building_anomaly_metrics.parquet"
)


# ============================================================
# BUILDING INVENTORY
# ============================================================

@st.cache_data(show_spinner=False)
def load_building_inventory():

    inventory = pd.read_parquet(
        BUILDING_INVENTORY_PATH,
        columns=[
            "building_id",
            "site_id",
            "primaryspaceusage"
        ]
    )

    return (
        inventory
        .drop_duplicates(subset=["building_id"])
        .sort_values(["site_id", "building_id"])
        .reset_index(drop=True)
    )


# ============================================================
# RISK INVENTORY
# ============================================================

@st.cache_data(show_spinner=False)
def load_risk_inventory():

    return pd.read_parquet(BUILDING_INVENTORY_PATH)


# ============================================================
# ANOMALY METRICS
# ============================================================

@st.cache_data(show_spinner=False)
def load_anomaly_metrics():

    return pd.read_parquet(ANOMALY_METRICS_PATH)


# ============================================================
# PORTFOLIO KPI CALCULATION
# ============================================================

def calculate_portfolio_kpis(building_ids=None):

    risk_inventory = load_risk_inventory()

    anomaly_metrics = load_anomaly_metrics()

    if building_ids is not None:

        risk_inventory = risk_inventory[
            risk_inventory["building_id"].isin(building_ids)
        ]

        anomaly_metrics = anomaly_metrics[
            anomaly_metrics["building_id"].isin(building_ids)
        ]

    total_buildings = risk_inventory["building_id"].nunique()

    total_sites = risk_inventory["site_id"].nunique()

    risk_scored_buildings = risk_inventory.loc[
        risk_inventory["composite_risk_score"].notna(),
        "building_id"
    ].nunique()

    risk_coverage_pct = (
        risk_scored_buildings / total_buildings * 100
        if total_buildings > 0
        else None
    )

    total_test_records = int(
        anomaly_metrics["test_records"].sum()
    )

    total_anomaly_records = int(
        anomaly_metrics["anomaly_records"].sum()
    )

    anomaly_rate_pct = (
        total_anomaly_records / total_test_records * 100
        if total_test_records > 0
        else None
    )

    return {
        "total_buildings": total_buildings,
        "total_sites": total_sites,
        "risk_scored_buildings": risk_scored_buildings,
        "risk_coverage_pct": risk_coverage_pct,
        "total_test_records": total_test_records,
        "total_anomaly_records": total_anomaly_records,
        "anomaly_rate_pct": anomaly_rate_pct
    }