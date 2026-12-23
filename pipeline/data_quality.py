"""Data quality assessment for historical inference records."""

import numpy as np
import pandas as pd

from pipeline.config import (
    REQUIRED_METADATA_COLUMNS,
)

from pipeline.input_validation import validate_request


def assess_data_quality(data, request):
    """Assess actual consumption eligibility without dropping records."""

    validate_request(request)

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Historical input data is empty.")

    if data.columns.duplicated().any():
        raise ValueError("Duplicate columns detected.")

    missing_columns = (
        set(REQUIRED_METADATA_COLUMNS)
        - set(data.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing metadata columns: {sorted(missing_columns)}"
        )

    result = data.copy()

    timestamps = result["timestamp"]

    if not pd.api.types.is_datetime64_any_dtype(timestamps):
        raise TypeError("Invalid timestamp data type.")

    if timestamps.isna().any():
        raise ValueError("Missing timestamps detected.")

    if timestamps.dt.tz is not None:
        raise ValueError("Expected timezone-naive timestamps.")

    if timestamps.duplicated().any():
        raise ValueError("Duplicate hourly timestamps detected.")

    if not timestamps.eq(timestamps.dt.floor("h")).all():
        raise ValueError("Non-hourly timestamps detected.")

    for column, expected in (
        ("site_id", request.site_id),
        ("building_id", request.building_id),
    ):
        if not result[column].eq(expected).fillna(False).all():
            raise ValueError(f"Unexpected {column} detected.")

    start = pd.Timestamp(request.start_date)

    end = (
        pd.Timestamp(request.end_date)
        + pd.Timedelta(days=1)
    )

    if not (
        timestamps.ge(start)
        & timestamps.lt(end)
    ).all():
        raise ValueError("Records outside requested dates.")

    target = pd.to_numeric(
        result["electricity_kwh"],
        errors="raise",
    ).astype("float64")

    missing_target = target.isna()

    infinite_target = pd.Series(
        np.isinf(target.to_numpy()),
        index=result.index,
    )

    negative_target = (
        target.lt(0)
        & ~infinite_target
    )

    flag_columns = [
        "electricity_imputed_flag",
        "missing_timestamp_flag",
    ]

    for column in flag_columns:

        if not pd.api.types.is_bool_dtype(result[column]):
            raise TypeError(
                f"Expected boolean quality flag: {column}"
            )

    imputed_flag = result["electricity_imputed_flag"]

    missing_timestamp_flag = result["missing_timestamp_flag"]

    unknown_quality_flag = (
        imputed_flag.isna()
        | missing_timestamp_flag.isna()
    )

    imputed_target = (
        imputed_flag.eq(True)
        .fillna(False)
        .astype(bool)
    )

    flagged_timestamp = (
        missing_timestamp_flag.eq(True)
        .fillna(False)
        .astype(bool)
    )

    actual_available = (
        ~missing_target
        & ~infinite_target
        & ~negative_target
        & ~imputed_target
        & ~flagged_timestamp
        & ~unknown_quality_flag
    )

    result["actual_available"] = actual_available

    result["actual_quality_status"] = np.select(
        [
            unknown_quality_flag,
            flagged_timestamp,
            missing_target,
            infinite_target,
            negative_target,
            imputed_target,
        ],
        [
            "Unknown Quality Flag",
            "Missing Timestamp",
            "Missing Consumption",
            "Infinite Consumption",
            "Negative Consumption",
            "Imputed Consumption",
        ],
        default="Valid",
    )

    expected_hours = (
        (request.end_date - request.start_date).days + 1
    ) * 24

    loaded_records = len(result)

    valid_records = int(actual_available.sum())

    excluded_records = loaded_records - valid_records

    missing_hourly_records = (
        expected_hours - loaded_records
    )

    summary = {
        "expected_hourly_records": expected_hours,

        "loaded_records": loaded_records,

        "missing_hourly_records": missing_hourly_records,

        "valid_actual_records": valid_records,

        "excluded_actual_records": excluded_records,

        "missing_consumption_records": int(
            missing_target.sum()
        ),

        "infinite_consumption_records": int(
            infinite_target.sum()
        ),

        "negative_consumption_records": int(
            negative_target.sum()
        ),

        "imputed_consumption_records": int(
            imputed_target.sum()
        ),

        "missing_timestamp_flag_records": int(
            flagged_timestamp.sum()
        ),

        "unknown_quality_flag_records": int(
            unknown_quality_flag.sum()
        ),

        "valid_zero_consumption_records": int(
            (actual_available & target.eq(0)).sum()
        ),

        "record_coverage_pct": (
            loaded_records / expected_hours * 100
        ),

        "valid_actual_coverage_pct": (
            valid_records / expected_hours * 100
        ),

        "actual_eligibility_pct": (
            valid_records / loaded_records * 100
        ),

        "quality_status_distribution": {
            str(key): int(value)
            for key, value in
            result["actual_quality_status"]
            .value_counts()
            .items()
        },

        "quality_issue_counts_may_overlap": True,
    }

    return result, summary
