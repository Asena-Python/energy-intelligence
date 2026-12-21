"""
Energy Intelligence - Anomaly Detection Module

Forecast residual-based anomaly detection and
continuous anomaly event aggregation.

Version: 1.0.0
"""

from pathlib import Path

import numpy as np
import pandas as pd


__version__ = "1.0.0"


SEVERITY_LEVELS = [
    "Normal",
    "Warning",
    "High",
    "Critical"
]


threshold_columns = [
    "warning_threshold_kwh",
    "high_threshold_kwh",
    "critical_threshold_kwh"
]


PROJECT_ROOT = Path(__file__).resolve().parents[1]


DEFAULT_THRESHOLD_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "anomaly_final"
    / "anomaly_threshold_registry.parquet"
)


def load_threshold_registry(path=None):
    """Load and validate the anomaly threshold registry."""

    path = (
        Path(path)
        if path is not None
        else DEFAULT_THRESHOLD_PATH
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Threshold registry not found: {path}"
        )

    thresholds = pd.read_parquet(path)

    required_columns = [
        "building_id",
        "warning_threshold_kwh",
        "high_threshold_kwh",
        "critical_threshold_kwh",
        "threshold_source",
        "calibration_confidence",
        "critical_threshold_low_support"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in thresholds.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing threshold columns: {missing_columns}"
        )

    if thresholds["building_id"].isna().any():
        raise ValueError(
            "Missing building threshold identifiers."
        )

    if not thresholds["building_id"].is_unique:
        raise ValueError(
            "Duplicate building threshold identifiers."
        )

    if not np.isfinite(
        thresholds[threshold_columns].to_numpy()
    ).all():
        raise ValueError(
            "Non-finite threshold values detected."
        )

    if thresholds[threshold_columns].lt(0).any().any():
        raise ValueError(
            "Negative threshold values detected."
        )

    valid_order = (
        thresholds["warning_threshold_kwh"]
        <= thresholds["high_threshold_kwh"]
    ) & (
        thresholds["high_threshold_kwh"]
        <= thresholds["critical_threshold_kwh"]
    )

    if not valid_order.all():
        raise ValueError(
            "Invalid anomaly threshold ordering."
        )

    return thresholds


def get_module_info():
    """Return anomaly detection module metadata."""

    return {
        "module_name": "Energy Intelligence Anomaly Detection",
        "version": __version__,
        "detection_method": "Forecast Residual",
        "threshold_method": "Building-Level Quantile",
        "warning_quantile": 0.95,
        "high_quantile": 0.99,
        "critical_quantile": 0.999,
        "anomaly_levels": ["High", "Critical"],
        "event_continuity_hours": 1,
        "persistent_event_hours": 24,
        "confirmed_anomaly_labels_available": False
    }



def detect_anomalies(predictions, thresholds):

    result = predictions.merge(
        thresholds[[
            "building_id",
            "warning_threshold_kwh",
            "high_threshold_kwh",
            "critical_threshold_kwh",
            "threshold_source",
            "calibration_confidence",
            "critical_threshold_low_support"
        ]],
        on="building_id",
        how="left",
        validate="many_to_one"
    )

    # Ensure complete threshold coverage
    assert result[threshold_columns].notna().all().all()

    absolute_error = result["absolute_residual_kwh"]

    # Classify statistical severity
    result["severity"] = np.select(
        [
            absolute_error.gt(
                result["critical_threshold_kwh"]
            ),
            absolute_error.gt(
                result["high_threshold_kwh"]
            ),
            absolute_error.gt(
                result["warning_threshold_kwh"]
            )
        ],
        [
            "Critical",
            "High",
            "Warning"
        ],
        default="Normal"
    )

    # High and Critical are anomaly candidates
    result["is_anomaly"] = result["severity"].isin(
        ["High", "Critical"]
    )

    # Identify direction of consumption deviation
    result["deviation_direction"] = np.select(
        [
            result["residual_kwh"].gt(0),
            result["residual_kwh"].lt(0)
        ],
        [
            "Above Expected",
            "Below Expected"
        ],
        default="No Deviation"
    )

    # Statistical severity score
    result["severity_score"] = (
        result["severity"]
        .map({
            "Normal": 0,
            "Warning": 1,
            "High": 2,
            "Critical": 3
        })
        .astype("int8")
    )

    # Relative threshold exceedance
    result["threshold_ratio"] = (
        result["absolute_residual_kwh"]
        / result["high_threshold_kwh"]
    )

    return result


def aggregate_anomaly_events(anomaly_data):

    # Retain High and Critical anomaly candidates
    events_input = (
        anomaly_data.loc[
            anomaly_data["is_anomaly"]
        ]
        .copy()
        .sort_values(
            ["building_id", "timestamp"]
        )
        .reset_index(drop=True)
    )

    events_input["timestamp"] = pd.to_datetime(
        events_input["timestamp"]
    )

    # Identify temporal discontinuities
    events_input["time_gap_hours"] = (
        events_input
        .groupby(
            "building_id",
            observed=True
        )["timestamp"]
        .diff()
        .dt.total_seconds()
        / 3600
    )

    # Identify building changes
    building_changed = (
        events_input["building_id"]
        .ne(events_input["building_id"].shift())
    )

    # Identify deviation direction changes
    direction_changed = (
        events_input["deviation_direction"]
        .ne(events_input["deviation_direction"].shift())
    )

    # Start a new event when continuity is broken
    events_input["new_event"] = (
        building_changed
        | direction_changed
        | events_input["time_gap_hours"].ne(1)
    )

    # Assign site-level event sequence
    events_input["event_sequence"] = (
        events_input["new_event"]
        .cumsum()
        .astype("int64")
    )

    # Severity indicators
    events_input["high_flag"] = (
        events_input["severity"].eq("High")
    )

    events_input["critical_flag"] = (
        events_input["severity"].eq("Critical")
    )

    # Aggregate event-level metrics
    event_df = (
        events_input.groupby(
            [
                "site_id",
                "building_id",
                "event_sequence"
            ],
            observed=True,
            dropna=False
        )
        .agg(
            primaryspaceusage=(
                "primaryspaceusage", "first"
            ),

            event_start=("timestamp", "min"),
            event_end=("timestamp", "max"),

            anomaly_hours=("timestamp", "size"),

            high_hours=("high_flag", "sum"),
            critical_hours=("critical_flag", "sum"),

            deviation_direction=(
                "deviation_direction", "first"
            ),

            max_severity_score=(
                "severity_score", "max"
            ),

            total_actual_kwh=("actual_kwh", "sum"),

            total_predicted_kwh=(
                "predicted_kwh", "sum"
            ),

            cumulative_residual_kwh=(
                "residual_kwh", "sum"
            ),

            cumulative_absolute_deviation_kwh=(
                "absolute_residual_kwh", "sum"
            ),

            max_absolute_residual_kwh=(
                "absolute_residual_kwh", "max"
            ),

            max_threshold_ratio=(
                "threshold_ratio", "max"
            ),

            mean_threshold_ratio=(
                "threshold_ratio", "mean"
            ),

            threshold_source=(
                "threshold_source", "first"
            ),

            calibration_confidence=(
                "calibration_confidence", "first"
            ),

            critical_threshold_low_support=(
                "critical_threshold_low_support", "first"
            )
        )
        .reset_index()
    )

    # Calculate inclusive hourly event duration
    event_df["duration_hours"] = (
        (
            event_df["event_end"]
            - event_df["event_start"]
        ).dt.total_seconds()
        / 3600
        + 1
    ).astype("int64")

    # Assign event severity
    event_df["event_severity"] = np.where(
        event_df["critical_hours"].gt(0),
        "Critical",
        "High"
    )

    # Mean absolute deviation during the event
    event_df["mean_absolute_deviation_kwh"] = (
        event_df["cumulative_absolute_deviation_kwh"]
        / event_df["anomaly_hours"]
    )

    # Generate unique event identifiers
    event_df["event_id"] = (
        event_df["site_id"].astype(str)
        + "_EVT_"
        + event_df["event_sequence"]
        .astype(str)
        .str.zfill(6)
    )

    # Sort chronologically within each building
    event_df = (
        event_df.sort_values(
            ["building_id", "event_start"]
        )
        .reset_index(drop=True)
    )

    return event_df

