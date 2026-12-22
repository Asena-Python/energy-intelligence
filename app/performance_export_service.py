"""Building performance CSV export service."""

from app.export_service import create_csv_export
from app.performance_service import get_filtered_performance


PERFORMANCE_EXPORT_COLUMNS = [
    "building_id",
    "site_id",
    "primaryspaceusage",
    "floor_area_sqm",
    "adjusted_annual_eui",
    "category_median_eui",
    "eui_ratio",
    "base_load_ratio_pct",
    "peak_power_kw",
    "load_factor_pct",
    "electricity_completeness_pct",
    "anomaly_rate_pct",
    "critical_rate_pct",
    "test_coverage_pct",
    "composite_risk_score",
    "inspection_priority",
]


def create_building_performance_export(
    building_ids=None,
    site_id=None,
    building_id=None,
):
    """Export historical performance for selected buildings."""

    data = get_filtered_performance(
        building_ids=building_ids
    )

    if site_id not in (None, "All Sites"):
        data = data.loc[data["site_id"].eq(site_id)]

    if building_id not in (None, "All Buildings"):
        data = data.loc[
            data["building_id"].eq(building_id)
        ]

    if data["building_id"].duplicated().any():
        raise ValueError(
            "Duplicate buildings in performance export."
        )

    data = data.sort_values(
        ["site_id", "building_id"]
    ).reset_index(drop=True)

    return create_csv_export(
        data=data,
        export_name="building_performance_historical",
        columns=PERFORMANCE_EXPORT_COLUMNS,
        site_id=site_id,
        building_id=building_id,
    )
