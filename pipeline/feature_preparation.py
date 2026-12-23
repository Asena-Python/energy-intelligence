"""Feature preparation using the registered model schema."""

import numpy as np
import pandas as pd

from pipeline.config import (
    EXPECTED_FEATURE_COUNT,
    EXPECTED_NUMERICAL_FEATURE_COUNT,
    EXPECTED_CATEGORICAL_FEATURE_COUNT,
)


FORBIDDEN_FEATURES = frozenset({
    "timestamp",
    "electricity_kwh",
    "electricity_imputed_flag",
    "missing_timestamp_flag",
    "actual_available",
    "actual_quality_status",
    "actual_kwh",
    "predicted_kwh",
    "residual_kwh",
    "absolute_residual_kwh",
})

EXPECTED_CATEGORICAL_FEATURES = (
    "building_id",
    "site_id",
    "primaryspaceusage",
    "sub_primaryspaceusage",
)


def validate_model_schema(model):
    """Validate the registered forecasting feature contract."""

    features = list(model.feature_order)

    numerical = list(model.numerical_features)

    categorical = list(model.categorical_features)

    if len(features) != EXPECTED_FEATURE_COUNT:
        raise ValueError("Unexpected model feature count.")

    if len(features) != len(set(features)):
        raise ValueError("Duplicate model features.")

    if len(numerical) != EXPECTED_NUMERICAL_FEATURE_COUNT:
        raise ValueError("Unexpected numerical feature count.")

    if len(categorical) != EXPECTED_CATEGORICAL_FEATURE_COUNT:
        raise ValueError("Unexpected categorical feature count.")

    if tuple(categorical) != EXPECTED_CATEGORICAL_FEATURES:
        raise ValueError("Unexpected categorical feature identities.")

    if set(numerical).intersection(categorical):
        raise ValueError("Overlapping feature groups.")

    if set(numerical).union(categorical) != set(features):
        raise ValueError("Incomplete model feature groups.")

    if FORBIDDEN_FEATURES.intersection(features):
        raise ValueError("Forbidden model features detected.")

    return features, numerical, categorical


def validate_feature_input(data, model):
    """Validate feature availability without transforming data."""

    features, numerical, categorical = validate_model_schema(
        model
    )

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Feature input is empty.")

    if data.columns.duplicated().any():
        raise ValueError("Duplicate input columns detected.")

    missing = set(features) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing model features: {sorted(missing)}"
        )

    return features, numerical, categorical


def prepare_model_features(data, model):
    """Prepare and validate model-ready feature records."""

    features, numerical, categorical = validate_feature_input(
        data,
        model,
    )

    prepared = model.prepare_features(data)

    if list(prepared.columns) != features:
        raise RuntimeError("Unexpected prepared feature order.")

    if prepared.shape != (len(data), len(features)):
        raise RuntimeError("Unexpected prepared feature shape.")

    if not prepared.index.equals(data.index):
        raise RuntimeError("Prepared feature index changed.")

    if not all(
        prepared[column].dtype == np.dtype("float64")
        for column in numerical
    ):
        raise RuntimeError("Unexpected numerical feature types.")

    if not all(
        pd.api.types.is_object_dtype(prepared[column])
        for column in categorical
    ):
        raise RuntimeError("Unexpected categorical feature types.")

    if np.isinf(
        prepared[numerical].to_numpy(dtype="float64")
    ).any():
        raise RuntimeError("Infinite prepared features detected.")

    missing_counts = prepared.isna().sum()

    summary = {
        "registry_version": str(model.registry_version),

        "input_records": len(data),

        "prepared_records": len(prepared),

        "feature_count": len(features),

        "numerical_feature_count": len(numerical),

        "categorical_feature_count": len(categorical),

        "feature_order_validated": True,

        "record_index_preserved": True,

        "missing_feature_values": int(
            missing_counts.sum()
        ),

        "records_with_missing_features": int(
            prepared.isna().any(axis=1).sum()
        ),

        "features_with_missing_values": int(
            missing_counts.gt(0).sum()
        ),

        "missing_values_by_feature": {
            str(column): int(count)
            for column, count in missing_counts.items()
            if count > 0
        },

        "infinite_values_remaining": 0,

        "records_dropped": 0,

        "feature_regeneration_performed": False,
    }

    return prepared, summary
