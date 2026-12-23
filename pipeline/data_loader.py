"""Memory-efficient historical feature data loading."""

import pandas as pd
import pyarrow.parquet as pq

from pipeline.config import (
    REQUIRED_METADATA_COLUMNS,
    EXPECTED_FEATURE_COUNT,
)

from pipeline.input_validation import (
    validate_building_identity,
)


def load_historical_data(request, feature_order):
    """Load historical records for a validated building request."""

    identity = validate_building_identity(request)

    if not isinstance(feature_order, (list, tuple)):
        raise TypeError(
            "Feature order must be a list or tuple."
        )

    if len(feature_order) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} model features."
        )

    if not all(
        isinstance(column, str) and column
        for column in feature_order
    ):
        raise ValueError("Invalid feature names.")

    if len(feature_order) != len(set(feature_order)):
        raise ValueError("Duplicate model features detected.")

    forbidden_features = {
        "timestamp",
        "electricity_kwh",
        "electricity_imputed_flag",
        "missing_timestamp_flag",
    }

    if forbidden_features.intersection(feature_order):
        raise ValueError(
            "Target or metadata leakage detected in model features."
        )

    required_columns = list(dict.fromkeys([
        *REQUIRED_METADATA_COLUMNS,
        *feature_order,
    ]))

    file_path = identity["feature_path"]

    parquet = pq.ParquetFile(file_path)

    available_columns = set(
        parquet.schema_arrow.names
    )

    missing_columns = (
        set(required_columns) - available_columns
    )

    if missing_columns:
        raise ValueError(
            f"Missing historical columns: "
            f"{sorted(missing_columns)}"
        )

    start_timestamp = pd.Timestamp(
        request.start_date
    )

    end_timestamp = (
        pd.Timestamp(request.end_date)
        + pd.Timedelta(days=1)
    )

    data = pd.read_parquet(
        file_path,
        engine="pyarrow",
        columns=required_columns,
        filters=[
            ("site_id", "==", request.site_id),
            ("building_id", "==", request.building_id),
            ("timestamp", ">=", start_timestamp),
            ("timestamp", "<", end_timestamp),
        ],
    )

    if data.empty:
        raise ValueError(
            "No historical records found for the request."
        )

    if data["timestamp"].isna().any():
        raise ValueError(
            "Missing timestamps detected."
        )

    if not pd.api.types.is_datetime64_any_dtype(
        data["timestamp"]
    ):
        raise TypeError(
            "Invalid timestamp data type."
        )

    if data["timestamp"].dt.tz is not None:
        raise ValueError(
            "Expected local timezone-naive timestamps."
        )

    if not data["site_id"].eq(
        request.site_id
    ).all():
        raise ValueError(
            "Unexpected site identifiers detected."
        )

    if not data["building_id"].eq(
        request.building_id
    ).all():
        raise ValueError(
            "Unexpected building identifiers detected."
        )

    if data.duplicated(
        subset=["building_id", "timestamp"]
    ).any():
        raise ValueError(
            "Duplicate hourly records detected."
        )

    if not (
        data["timestamp"].ge(start_timestamp)
        & data["timestamp"].lt(end_timestamp)
    ).all():
        raise ValueError(
            "Records outside the requested date range."
        )

    if not data["timestamp"].eq(
        data["timestamp"].dt.floor("h")
    ).all():
        raise ValueError(
            "Non-hourly timestamps detected."
        )

    data = (
        data.loc[:, required_columns]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    return data
