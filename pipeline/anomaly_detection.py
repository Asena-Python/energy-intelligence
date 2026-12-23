"""Hourly anomaly detection for the historical inference pipeline."""

import numpy as np
import pandas as pd

from pipeline.config import (
    THRESHOLD_REGISTRY_PATH,
    FORECAST_OUTPUT_COLUMNS,
    ANOMALY_LEVELS,
    ANOMALY_CANDIDATE_LEVELS,
)

from src.anomaly_detection import (
    load_threshold_registry,
    detect_anomalies,
)


THRESHOLD_COLUMNS = [
    "warning_threshold_kwh",
    "high_threshold_kwh",
    "critical_threshold_kwh",
]

THRESHOLD_METADATA_COLUMNS = [
    "threshold_source",
    "calibration_confidence",
    "critical_threshold_low_support",
]


def initialize_threshold_registry():
    """Load the existing calibrated anomaly thresholds."""

    return load_threshold_registry(
        THRESHOLD_REGISTRY_PATH
    )


def generate_hourly_anomalies(forecasts, thresholds):
    """Evaluate eligible forecasts using existing anomaly thresholds."""

    if not isinstance(forecasts, pd.DataFrame):
        raise TypeError(
            "Forecast input must be a pandas DataFrame."
        )

    if forecasts.empty:
        raise ValueError("Forecast input is empty.")

    if not forecasts.columns.is_unique:
        raise ValueError("Duplicate forecast columns.")

    missing = (
        set(FORECAST_OUTPUT_COLUMNS)
        - set(forecasts.columns)
    )

    if missing:
        raise ValueError(
            f"Missing forecast columns: {sorted(missing)}"
        )

    if forecasts.duplicated(
        ["building_id", "timestamp"]
    ).any():
        raise ValueError("Duplicate forecast records.")

    if not pd.api.types.is_bool_dtype(
        forecasts["actual_available"]
    ):
        raise TypeError("Invalid actual availability type.")

    if forecasts["actual_available"].isna().any():
        raise ValueError("Missing actual availability flags.")

    if not isinstance(thresholds, pd.DataFrame):
        raise TypeError(
            "Threshold registry must be a DataFrame."
        )

    required_thresholds = {
        "building_id",
        "site_id",
        *THRESHOLD_COLUMNS,
        *THRESHOLD_METADATA_COLUMNS,
    }

    if not required_thresholds.issubset(
        thresholds.columns
    ):
        raise ValueError("Incomplete threshold registry.")

    if not thresholds.columns.is_unique:
        raise ValueError("Duplicate threshold columns.")

    if (
        thresholds["building_id"].isna().any()
        or not thresholds["building_id"].is_unique
    ):
        raise ValueError("Invalid threshold building IDs.")

    threshold_values = thresholds[
        THRESHOLD_COLUMNS
    ].to_numpy(dtype="float64")

    if (
        not np.isfinite(threshold_values).all()
        or (threshold_values < 0).any()
    ):
        raise ValueError("Invalid threshold values.")

    if not (
        (
            threshold_values[:, 0]
            <= threshold_values[:, 1]
        ).all()
        and (
            threshold_values[:, 1]
            <= threshold_values[:, 2]
        ).all()
    ):
        raise ValueError("Invalid threshold ordering.")

    registry = thresholds.set_index("building_id")

    output = forecasts.copy()

    available = output["actual_available"].to_numpy(
        dtype=bool
    )

    covered = output["building_id"].isin(
        registry.index
    ).to_numpy()

    registered_sites = output["building_id"].map(
        registry["site_id"]
    )

    if not registered_sites[covered].eq(
        output.loc[covered, "site_id"]
    ).all():
        raise ValueError("Threshold site identity mismatch.")

    eligible = available & covered

    output["threshold_available"] = covered

    output["anomaly_evaluated"] = eligible

    output["anomaly_evaluation_status"] = np.select(
        [
            ~available,
            ~covered,
        ],
        [
            "Actual Unavailable",
            "Threshold Unavailable",
        ],
        default="Evaluated",
    )

    for column in THRESHOLD_COLUMNS:

        output[column] = output["building_id"].map(
            registry[column]
        ).astype("float64")

    for column in [
        "threshold_source",
        "calibration_confidence",
    ]:

        output[column] = output["building_id"].map(
            registry[column]
        ).astype("string")

    output["critical_threshold_low_support"] = (
        output["building_id"].map(
            registry["critical_threshold_low_support"]
        ).astype("boolean")
    )

    output["severity"] = pd.array(
        [pd.NA] * len(output),
        dtype="string",
    )

    output["is_anomaly"] = pd.array(
        [pd.NA] * len(output),
        dtype="boolean",
    )

    output["severity_score"] = pd.array(
        [pd.NA] * len(output),
        dtype="Int8",
    )

    output["deviation_direction"] = pd.array(
        [pd.NA] * len(output),
        dtype="string",
    )

    output["threshold_ratio"] = np.nan

    if eligible.any():

        selected = forecasts.loc[
            eligible,
            list(FORECAST_OUTPUT_COLUMNS),
        ].copy()

        residuals = selected[
            "residual_kwh"
        ].to_numpy(dtype="float64")

        absolute_residuals = selected[
            "absolute_residual_kwh"
        ].to_numpy(dtype="float64")

        if (
            not np.isfinite(residuals).all()
            or not np.isfinite(absolute_residuals).all()
            or not np.allclose(
                absolute_residuals,
                np.abs(residuals),
            )
        ):
            raise ValueError(
                "Invalid eligible residual values."
            )

        selected_thresholds = thresholds.loc[
            thresholds["building_id"].isin(
                selected["building_id"]
            ),
            [
                "building_id",
                *THRESHOLD_COLUMNS,
                *THRESHOLD_METADATA_COLUMNS,
            ],
        ].copy()

        # Reuse the original anomaly detection logic.

        with np.errstate(
            divide="ignore",
            invalid="ignore",
        ):

            detected = detect_anomalies(
                selected,
                selected_thresholds,
            )

        if len(detected) != len(selected):
            raise RuntimeError(
                "Anomaly record count changed."
            )

        # Compare identity values independently of merge-related
        # categorical dtype changes.

        building_order_preserved = np.array_equal(
            detected["building_id"].astype("string").to_numpy(),
            selected["building_id"].astype("string").to_numpy(),
        )

        timestamp_order_preserved = np.array_equal(
            detected["timestamp"].to_numpy(),
            selected["timestamp"].to_numpy(),
        )

        if not (
            building_order_preserved
            and timestamp_order_preserved
        ):
            raise RuntimeError(
                "Anomaly record order changed."
            )

        if not detected["severity"].isin(
            ANOMALY_LEVELS
        ).all():
            raise RuntimeError(
                "Unexpected anomaly classification."
            )

        expected_candidates = detected[
            "severity"
        ].isin(ANOMALY_CANDIDATE_LEVELS)

        if not np.array_equal(
            detected["is_anomaly"].to_numpy(dtype=bool),
            expected_candidates.to_numpy(dtype=bool),
        ):
            raise RuntimeError(
                "Anomaly candidate classification mismatch."
            )

        for column in [
            "severity",
            "is_anomaly",
            "severity_score",
            "deviation_direction",
        ]:

            output.loc[eligible, column] = (
                detected[column].to_numpy()
            )

        # A zero high threshold does not define a valid ratio.

        denominator = detected[
            "high_threshold_kwh"
        ].to_numpy(dtype="float64")

        numerator = detected[
            "absolute_residual_kwh"
        ].to_numpy(dtype="float64")

        ratios = np.divide(
            numerator,
            denominator,
            out=np.full(len(detected), np.nan),
            where=denominator > 0,
        )

        if np.isinf(ratios).any():
            raise RuntimeError(
                "Infinite threshold ratios detected."
            )

        output.loc[
            eligible,
            "threshold_ratio",
        ] = ratios

    evaluated = output.loc[
        output["anomaly_evaluated"]
    ]

    level_counts = (
        evaluated["severity"]
        .value_counts()
        .reindex(ANOMALY_LEVELS, fill_value=0)
    )

    evaluated_records = len(evaluated)

    candidate_records = int(
        evaluated["is_anomaly"].sum()
    )

    summary = {
        "forecast_records": len(output),

        "evaluated_records": evaluated_records,

        "unevaluated_records": (
            len(output) - evaluated_records
        ),

        "actual_unavailable_records": int(
            (~available).sum()
        ),

        "threshold_unavailable_records": int(
            (~covered).sum()
        ),

        "eligible_actual_without_threshold": int(
            (available & ~covered).sum()
        ),

        "normal_records": int(level_counts["Normal"]),

        "warning_records": int(level_counts["Warning"]),

        "high_records": int(level_counts["High"]),

        "critical_records": int(level_counts["Critical"]),

        "anomaly_candidate_records": candidate_records,

        "anomaly_rate_pct": (
            candidate_records / evaluated_records * 100
            if evaluated_records else None
        ),

        "evaluation_coverage_pct": (
            evaluated_records / len(output) * 100
        ),

        "undefined_threshold_ratio_records": int(
            evaluated["threshold_ratio"].isna().sum()
        ),

        "low_support_critical_threshold_records": int(
            evaluated[
                "critical_threshold_low_support"
            ].sum()
        ),

        "records_dropped": (
            len(forecasts) - len(output)
        ),

        "threshold_recalibration_performed": False,

        "confirmed_fault_detection": False,
    }

    return output, summary
