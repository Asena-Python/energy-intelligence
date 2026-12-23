"""Reusable Streamlit CSV and Excel download components."""

import streamlit as st

from app.excel_export_service import (
    dataframe_to_excel_bytes,
    EXCEL_MIME_TYPE,
)


@st.cache_data(show_spinner=False, max_entries=32)
def get_cached_excel_bytes(data):
    """Reuse Excel files for unchanged export datasets."""

    return dataframe_to_excel_bytes(data)



def format_export_size(size_bytes):
    """Return a human-readable export file size."""

    if size_bytes < 1024:
        return f"{size_bytes:,} B"

    if size_bytes < 1024 ** 2:
        return f"{size_bytes / 1024:,.2f} KiB"

    return f"{size_bytes / 1024 ** 2:,.2f} MiB"


def render_csv_download(
    payload,
    label,
    key,
    help_text=None,
):
    """Render validated CSV and Excel download buttons."""

    required = {
        "filename",
        "data",
        "mime",
        "row_count",
        "column_count",
        "size_bytes",
        "is_empty",
    }

    missing = required.difference(payload)

    if missing:
        raise ValueError(
            f"Missing export payload fields: {sorted(missing)}"
        )

    if not isinstance(payload["data"], bytes):
        raise TypeError("CSV download data must be bytes.")

    if payload["size_bytes"] != len(payload["data"]):
        raise ValueError("CSV payload size mismatch.")

    if payload["row_count"] < 0:
        raise ValueError("Invalid export row count.")

    if payload["is_empty"] != (payload["row_count"] == 0):
        raise ValueError("Export availability mismatch.")

    st.download_button(
        label=label,
        data=payload["data"],
        file_name=payload["filename"],
        mime=payload["mime"],
        key=key,
        help=help_text,
        disabled=payload["is_empty"],
        on_click="ignore",
        width="stretch",
        icon=":material/download:",
    )

    if "export_dataframe" in payload:

        excel_filename = (
            payload["filename"].removesuffix(".csv")
            + ".xlsx"
        )

        excel_bytes = (
            b""
            if payload["is_empty"]
            else get_cached_excel_bytes(
                payload["export_dataframe"]
            )
        )

        st.download_button(
            label="Download Excel (.xlsx)",
            data=excel_bytes,
            file_name=excel_filename,
            mime=EXCEL_MIME_TYPE,
            key=f"{key}_xlsx",
            help="Download a formatted Excel workbook.",
            disabled=payload["is_empty"],
            on_click="ignore",
            width="stretch",
            icon=":material/download:",
        )

    if payload["is_empty"]:
        st.caption("No records available for export.")
    else:
        st.caption(
            f"{payload['row_count']:,} records | "
            f"{payload['column_count']} columns | "
            f"{format_export_size(payload['size_bytes'])}"
        )

    return {
        "filename": payload["filename"],
        "row_count": payload["row_count"],
        "download_available": not payload["is_empty"],
    }
