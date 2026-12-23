"""Strict JSON serialization for historical inference results."""

from datetime import date, datetime
from copy import deepcopy
import json
import math

import numpy as np
import pandas as pd

from pipeline.result_validation import (
    EXPECTED_RESULT_FIELDS,
    METADATA_FIELDS,
    DATAFRAME_FIELDS,
    validate_pipeline_result,
)


SERIALIZATION_VERSION = "1.0.0"


def to_json_value(value):
    """Convert supported values into strict JSON-compatible types."""

    if value is None or value is pd.NA or value is pd.NaT:

        return None

    if isinstance(value, (bool, np.bool_)):

        return bool(value)

    if isinstance(value, (int, np.integer)):

        return int(value)

    if isinstance(value, (float, np.floating)):

        value = float(value)

        if math.isnan(value):

            return None

        if not math.isfinite(value):

            raise ValueError(
                "Infinite values cannot be serialized."
            )

        return value

    if isinstance(value, np.datetime64):

        if np.isnat(value):

            return None

        return pd.Timestamp(value).isoformat()

    if isinstance(value, (pd.Timestamp, datetime, date)):

        return value.isoformat()

    if isinstance(value, str):

        return value

    if isinstance(value, dict):

        if not all(
            isinstance(key, str)
            for key in value
        ):

            raise TypeError(
                "JSON object keys must be strings."
            )

        return {
            key: to_json_value(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            to_json_value(item)
            for item in value
        ]

    raise TypeError(
        f"Unsupported serialization type: {type(value)}"
    )


def serialize_dataframe(frame):
    """Serialize a DataFrame while preserving rows and columns."""

    if not isinstance(frame, pd.DataFrame):

        raise TypeError(
            "Serialization input must be a DataFrame."
        )

    if not frame.columns.is_unique:

        raise ValueError(
            "Duplicate DataFrame columns."
        )

    columns = frame.columns.tolist()

    if not all(
        isinstance(column, str)
        for column in columns
    ):

        raise TypeError(
            "DataFrame column names must be strings."
        )

    records = []

    for row in frame.itertuples(
        index=False,
        name=None,
    ):

        records.append({
            column: to_json_value(value)
            for column, value in zip(
                columns,
                row,
                strict=True,
            )
        })

    if len(records) != len(frame):

        raise RuntimeError(
            "Serialized record count mismatch."
        )

    return {
        "columns": columns,
        "record_count": len(records),
        "records": records,
    }


def serialize_pipeline_result(result, request):
    """Validate and serialize the complete pipeline result."""

    validation = validate_pipeline_result(
        result,
        request,
    )

    payload = {}

    for name in EXPECTED_RESULT_FIELDS:

        value = getattr(result, name)

        if name in DATAFRAME_FIELDS:

            payload[name] = serialize_dataframe(
                value
            )

        elif name in METADATA_FIELDS:

            payload[name] = to_json_value(
                deepcopy(value)
            )

        else:

            raise RuntimeError(
                f"Unknown result field: {name}"
            )

    if tuple(payload) != EXPECTED_RESULT_FIELDS:

        raise RuntimeError(
            "Serialized result contract mismatch."
        )

    for name in DATAFRAME_FIELDS:

        if payload[name]["record_count"] != len(
            getattr(result, name)
        ):

            raise RuntimeError(
                f"Serialized record mismatch: {name}"
            )

    payload["execution_summary"]["serialization"] = {
        "serialization_version":
            SERIALIZATION_VERSION,

        "serialization_format": "JSON",

        "dataframe_format": "Records With Schema",

        "timestamp_format": "ISO 8601",

        "timestamp_convention": "local",

        "missing_value_representation": "null",

        "dataframe_index_included": False,

        "result_contract_fields":
            len(EXPECTED_RESULT_FIELDS),

        "dataframe_fields":
            len(DATAFRAME_FIELDS),

        "metadata_fields":
            len(METADATA_FIELDS),

        "result_validation_passed":
            validation["validation_passed"],

        "result_validation_checks":
            validation["total_checks"],

        "hourly_records_preserved": True,

        "event_records_preserved": True,
    }

    json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
    )

    return payload


def pipeline_result_to_json(
    result,
    request,
    indent=None,
):
    """Return a strict JSON string for a validated result."""

    payload = serialize_pipeline_result(
        result,
        request,
    )

    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        indent=indent,
    )
