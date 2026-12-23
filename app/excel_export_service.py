"""Centralized Excel export utilities for Energy Intelligence."""

from datetime import datetime
from io import BytesIO

import numpy as np
import pandas as pd

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from app.export_service import (
    build_export_filename,
    prepare_export_data,
)


EXCEL_MIME_TYPE = (
    "application/vnd.openxmlformats-officedocument."
    "spreadsheetml.sheet"
)

HEADER_BACKGROUND = "172233"
HEADER_TEXT = "FFFFFF"


def normalize_excel_value(value):
    """Preserve numeric values and represent missing data as blank."""

    if pd.isna(value):
        return None

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, pd.Timestamp):
        value = value.to_pydatetime()

    if isinstance(value, datetime):
        if value.tzinfo is not None:
            raise ValueError(
                "Timezone-aware timestamps require explicit conversion."
            )

    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("Non-finite numeric value detected.")

    return value


def dataframe_to_excel_bytes(data, columns=None):
    """Create a formatted Excel workbook in memory."""

    prepared = prepare_export_data(
        data,
        columns=columns,
    )

    if len(prepared) > 1048575:
        raise ValueError("Excel row limit exceeded.")

    if len(prepared.columns) > 16384:
        raise ValueError("Excel column limit exceeded.")

    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "Energy Intelligence"

    worksheet.append(
        [str(column) for column in prepared.columns]
    )

    for cell in worksheet[1]:

        cell.data_type = "s"

        cell.fill = PatternFill(
            fill_type="solid",
            fgColor=HEADER_BACKGROUND,
        )

        cell.font = Font(
            color=HEADER_TEXT,
            bold=True,
        )

        cell.alignment = Alignment(
            vertical="center",
            wrap_text=True,
        )

    worksheet.row_dimensions[1].height = 32

    for row_index, row in enumerate(
        prepared.itertuples(index=False, name=None),
        start=2,
    ):

        for column_index, value in enumerate(row, start=1):

            value = normalize_excel_value(value)

            cell = worksheet.cell(
                row=row_index,
                column=column_index,
                value=value,
            )

            # Preserve text without executing Excel formulas.
            if isinstance(value, str):
                cell.data_type = "s"

            elif isinstance(value, datetime):
                cell.number_format = "yyyy-mm-dd hh:mm:ss"

            elif isinstance(value, float):
                cell.number_format = "#,##0.00##"

    worksheet.freeze_panes = "A2"

    worksheet.auto_filter.ref = worksheet.dimensions

    for column_index, column_name in enumerate(
        prepared.columns,
        start=1,
    ):

        sample = prepared[column_name].head(500)

        sample_width = max(
            (
                len(str(value))
                for value in sample
                if not pd.isna(value)
            ),
            default=0,
        )

        width = min(
            60,
            max(
                14,
                len(str(column_name)) + 3,
                sample_width + 2,
            ),
        )

        worksheet.column_dimensions[
            get_column_letter(column_index)
        ].width = width

    buffer = BytesIO()

    workbook.save(buffer)
    workbook.close()

    return buffer.getvalue()


def create_excel_export(
    data,
    export_name,
    columns=None,
    site_id=None,
    building_id=None,
    start_date=None,
    end_date=None,
):
    """Build a downloadable Excel export payload."""

    prepared = prepare_export_data(
        data,
        columns=columns,
    )

    csv_filename = build_export_filename(
        export_name=export_name,
        site_id=site_id,
        building_id=building_id,
        start_date=start_date,
        end_date=end_date,
    )

    filename = csv_filename.removesuffix(".csv") + ".xlsx"

    excel_bytes = dataframe_to_excel_bytes(prepared)

    return {
        "filename": filename,
        "data": excel_bytes,
        "mime": EXCEL_MIME_TYPE,
        "row_count": len(prepared),
        "column_count": len(prepared.columns),
        "size_bytes": len(excel_bytes),
        "is_empty": prepared.empty,
    }
