import numpy as np
import pandas as pd


# ========================================================
# ENERGY DEMAND AND LOAD PERFORMANCE KPIs
# ========================================================

def calculate_demand_kpis(data):
    """Calculate demand KPIs from observed hourly energy records."""

    required_columns = {
        "timestamp",
        "actual_kwh"
    }

    missing_columns = required_columns.difference(
        data.columns
    )

    if missing_columns:
        raise ValueError(
            f"Missing demand columns: {sorted(missing_columns)}"
        )

    if data.empty:
        raise ValueError("No energy consumption records available.")

    demand_data = data[
        ["timestamp", "actual_kwh"]
    ].copy()

    demand_data["timestamp"] = pd.to_datetime(
        demand_data["timestamp"],
        errors="coerce"
    )

    demand_data["actual_kwh"] = pd.to_numeric(
        demand_data["actual_kwh"],
        errors="coerce"
    )

    valid_mask = (
        demand_data["timestamp"].notna()
        & np.isfinite(demand_data["actual_kwh"])
        & demand_data["actual_kwh"].ge(0)
    )

    demand_data = (
        demand_data.loc[valid_mask]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    if demand_data.empty:
        raise ValueError("No valid demand records available.")

    if demand_data["timestamp"].duplicated().any():
        raise ValueError("Duplicate hourly timestamps detected.")

    # Convert hourly energy consumption to average demand
    interval_hours = 1.0

    demand_data["demand_kw"] = (
        demand_data["actual_kwh"] / interval_hours
    )

    # Calculate demand statistics
    base_load_kw = float(
        demand_data["demand_kw"].quantile(0.05)
    )

    peak_demand_kw = float(
        demand_data["demand_kw"].max()
    )

    average_demand_kw = float(
        demand_data["demand_kw"].mean()
    )

    # Identify peak demand time
    peak_index = demand_data["demand_kw"].idxmax()

    peak_demand_time = demand_data.loc[
        peak_index, "timestamp"
    ]

    peak_occurrence_count = int(
        demand_data["demand_kw"]
        .eq(peak_demand_kw)
        .sum()
    )

    # Calculate load performance ratios
    load_factor_pct = (
        average_demand_kw / peak_demand_kw * 100
        if peak_demand_kw > 0
        else None
    )

    base_load_ratio_pct = (
        base_load_kw / average_demand_kw * 100
        if average_demand_kw > 0
        else None
    )

    return {
        "base_load_kw": base_load_kw,
        "peak_demand_kw": peak_demand_kw,
        "average_demand_kw": average_demand_kw,
        "load_factor_pct": load_factor_pct,
        "base_load_ratio_pct": base_load_ratio_pct,
        "peak_demand_time": peak_demand_time,
        "peak_occurrence_count": peak_occurrence_count,
        "total_energy_kwh": float(
            demand_data["actual_kwh"].sum()
        ),
        "valid_observations": len(demand_data),
        "excluded_observations": len(data) - len(demand_data),
        "measurement_interval_hours": interval_hours,
        "base_load_method": "5th Percentile (P5)"
    }