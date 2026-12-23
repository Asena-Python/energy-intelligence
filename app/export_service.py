"""Central CSV export utilities for Energy Intelligence."""

import re
from datetime import date, datetime

import pandas as pd


CSV_ENCODING = "utf-8-sig"
CSV_SEPARATOR = ","
CSV_MIME_TYPE = "text/csv"


def sanitize_filename(value):
    """Convert a value into a safe filename component."""

    value = str(value).strip()

    value = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        value,
    ).strip("_")

    return value or "export"


def build_export_filename(
    export_name,
    site_id=None,
    building_id=None,
    start_date=None,
    end_date=None,
):
    """Build a descriptive CSV export filename."""

    if (start_date is None) != (end_date is None):
        raise ValueError(
            "Both start_date and end_date must be provided."
        )

    parts = [
        "energy_intelligence",
        sanitize_filename(export_name),
    ]

    if site_id is not None:
        parts.append(sanitize_filename(site_id))

    if building_id is not None:
        parts.append(sanitize_filename(building_id))

    if start_date is not None:

        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)

        if pd.isna(start) or pd.isna(end):
            raise ValueError("Invalid export dates.")

        if start > end:
            raise ValueError(
                "Start date cannot exceed end date."
            )

        parts.extend([
            start.strftime("%Y-%m-%d"),
            end.strftime("%Y-%m-%d"),
        ])

    return "_".join(parts) + ".csv"


def prepare_export_data(data, columns=None):
    """Validate and prepare a copy of the export dataset."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Export data must be a DataFrame.")

    if not data.columns.is_unique:
        raise ValueError(
            "Export data contains duplicate column names."
        )

    if columns is not None:

        columns = list(columns)

        if len(columns) != len(set(columns)):
            raise ValueError(
                "Export column selection contains duplicates."
            )

        missing_columns = [
            column
            for column in columns
            if column not in data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing export columns: {missing_columns}"
            )

        prepared = data.loc[:, columns].copy()

    else:
        prepared = data.copy()

    if len(prepared.columns) == 0:
        raise ValueError(
            "Export data must contain at least one column."
        )

    return prepared


def protect_csv_text(value):
    """Protect spreadsheet users against CSV formula injection."""

    if isinstance(value, str):

        stripped = value.lstrip()

        if (
            stripped.startswith(("=", "+", "-", "@"))
            or value.startswith(("\t", "\r", "\n"))
        ):
            return "'" + value

    return value


def dataframe_to_csv_bytes(data, columns=None):
    """Serialize a DataFrame into UTF-8 BOM encoded CSV bytes."""

    prepared = prepare_export_data(data, columns)

    for column in prepared.columns:

        series = prepared[column]

        if (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
        ):
            prepared[column] = (
                series.astype(object).map(protect_csv_text)
            )

    csv_text = prepared.to_csv(
        index=False,
        sep=CSV_SEPARATOR,
        na_rep="",
        date_format="%Y-%m-%dT%H:%M:%S",
        lineterminator="\n",
    )

    return csv_text.encode(CSV_ENCODING)


def create_csv_export(
    data,
    export_name,
    columns=None,
    site_id=None,
    building_id=None,
    start_date=None,
    end_date=None,
):
    """Create a complete CSV download payload."""

    prepared = prepare_export_data(data, columns)

    filename = build_export_filename(
        export_name=export_name,
        site_id=site_id,
        building_id=building_id,
        start_date=start_date,
        end_date=end_date,
    )

    csv_bytes = dataframe_to_csv_bytes(prepared)

    return {
        "filename": filename,
        "data": csv_bytes,
        "mime": CSV_MIME_TYPE,
        "row_count": len(prepared),
        "column_count": len(prepared.columns),
        "size_bytes": len(csv_bytes),
        "is_empty": prepared.empty,
        "export_dataframe": prepared,
    }