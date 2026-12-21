import numpy as np
import pandas as pd


# ========================================================
# HOURLY BUILDING LOAD PROFILE
# ========================================================

def calculate_hourly_load_profile(data):
    """Calculate weekday and weekend hourly consumption profiles."""

    required_columns = {
        "timestamp",
        "actual_kwh"
    }

    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing energy columns: {sorted(missing_columns)}"
        )

    if data.empty:
        raise ValueError("No energy consumption records available.")

    profile_data = data[
        ["timestamp", "actual_kwh"]
    ].copy()

    profile_data["timestamp"] = pd.to_datetime(
        profile_data["timestamp"]
    )

    profile_data["actual_kwh"] = pd.to_numeric(
        profile_data["actual_kwh"],
        errors="coerce"
    )

    valid_mask = (
        profile_data["timestamp"].notna()
        & np.isfinite(profile_data["actual_kwh"])
        & profile_data["actual_kwh"].ge(0)
    )

    profile_data = profile_data.loc[valid_mask].copy()

    if profile_data.empty:
        raise ValueError("No valid consumption records available.")

    if profile_data["timestamp"].duplicated().any():
        raise ValueError("Duplicate hourly timestamps detected.")

    # Extract temporal information
    profile_data["hour"] = (
        profile_data["timestamp"].dt.hour
    )

    profile_data["day_of_week"] = (
        profile_data["timestamp"].dt.dayofweek
    )

    profile_data["day_type"] = np.where(
        profile_data["day_of_week"] < 5,
        "Weekday",
        "Weekend"
    )

    # Calculate hourly consumption statistics
    hourly_profile = (
        profile_data
        .groupby(
            ["day_type", "hour"],
            as_index=False
        )
        .agg(
            average_consumption_kwh=(
                "actual_kwh", "mean"
            ),
            median_consumption_kwh=(
                "actual_kwh", "median"
            ),
            maximum_consumption_kwh=(
                "actual_kwh", "max"
            ),
            observation_count=(
                "actual_kwh", "count"
            )
        )
    )

    # Preserve all 24 hours for both day types
    full_index = pd.MultiIndex.from_product(
        [
            ["Weekday", "Weekend"],
            range(24)
        ],
        names=["day_type", "hour"]
    )

    hourly_profile = (
        hourly_profile
        .set_index(["day_type", "hour"])
        .reindex(full_index)
        .reset_index()
    )

    hourly_profile["observation_count"] = (
        hourly_profile["observation_count"]
        .fillna(0)
        .astype(int)
    )

    return hourly_profile