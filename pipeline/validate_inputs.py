"""Multi-building regression validation for pipeline inputs."""

from datetime import date
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.config import (
    PROJECT_ROOT,
    FEATURE_DATA_DIR,
    RISK_INVENTORY_PATH,
    REQUIRED_METADATA_COLUMNS,
)

from pipeline.contracts import PipelineRequest

from pipeline.input_validation import (
    validate_request,
    validate_building_identity,
)

from pipeline.data_loader import load_historical_data

from pipeline.data_quality import assess_data_quality

from mlops.registry_inference import RegistryForecaster


START_DATE = date(2017, 10, 1)
END_DATE = date(2017, 10, 7)

BUILDINGS_PER_SITE = 5

REPORT_DIR = PROJECT_ROOT / "reports" / "mlops"


def select_validation_buildings(inventory):
    """Select buildings across sites and usage categories."""

    selected = []

    for site_id, group in inventory.groupby(
        "site_id",
        sort=True,
    ):

        group = group.sort_values("building_id")

        diverse = group.drop_duplicates(
            subset=["primaryspaceusage"]
        ).head(BUILDINGS_PER_SITE)

        remaining = group.loc[
            ~group["building_id"].isin(
                diverse["building_id"]
            )
        ]

        additional_count = (
            BUILDINGS_PER_SITE - len(diverse)
        )

        sample = pd.concat([
            diverse,
            remaining.head(additional_count),
        ])

        selected.append(sample)

    return pd.concat(
        selected,
        ignore_index=True,
    )


def validate_pipeline_inputs():
    """Validate request, loading and quality integration."""

    started = perf_counter()

    inventory = pd.read_parquet(
        RISK_INVENTORY_PATH,
        columns=[
            "site_id",
            "building_id",
            "primaryspaceusage",
        ],
    )

    model = RegistryForecaster(alias="champion")

    feature_order = model.feature_order

    expected_columns = list(dict.fromkeys([
        *REQUIRED_METADATA_COLUMNS,
        *feature_order,
    ]))

    print("=" * 70)
    print("PIPELINE INPUT REGRESSION VALIDATION")
    print("=" * 70)

    # Portfolio-wide identifier validation

    identity_count = 0

    for row in inventory.itertuples(index=False):

        request = PipelineRequest(
            site_id=row.site_id,
            building_id=row.building_id,
            start_date=START_DATE,
            end_date=END_DATE,
        )

        validate_request(request)

        identity_count += 1

    # Portfolio-wide feature schema validation

    schema_count = 0

    for site_id in sorted(
        inventory["site_id"].unique()
    ):

        path = FEATURE_DATA_DIR / f"{site_id}.parquet"

        assert path.is_file(), (
            f"Missing feature file: {site_id}"
        )

        schema = pq.ParquetFile(path).schema_arrow

        missing = (
            set(expected_columns) - set(schema.names)
        )

        assert not missing, (
            f"Missing columns in {site_id}: {missing}"
        )

        schema_count += 1

    # Multi-building runtime validation

    sample = select_validation_buildings(inventory)

    results = []

    for index, row in enumerate(
        sample.itertuples(index=False),
        start=1,
    ):

        request = PipelineRequest(
            site_id=row.site_id,
            building_id=row.building_id,
            start_date=START_DATE,
            end_date=END_DATE,
        )

        identity = validate_building_identity(request)

        record = {
            "site_id": row.site_id,
            "building_id": row.building_id,
            "primaryspaceusage": row.primaryspaceusage,
            "identity_validated": identity[
                "identity_validated"
            ],
            "registry_version": model.registry_version,
        }

        try:

            data = load_historical_data(
                request,
                feature_order,
            )

        except ValueError as exc:

            if str(exc) != (
                "No historical records found for the request."
            ):
                raise

            record.update({
                "status": "No Historical Records",
                "expected_records": 168,
                "loaded_records": 0,
                "valid_actual_records": 0,
                "excluded_actual_records": 0,
                "missing_hourly_records": 168,
                "record_coverage_pct": 0.0,
                "valid_actual_coverage_pct": 0.0,
                "schema_valid": True,
                "chronological_order_valid": True,
                "unique_timestamps": True,
                "input_preserved": True,
                "record_accounting_valid": True,
                "quality_status_accounting_valid": True,
                "memory_kib": 0.0,
            })

        else:

            original = data.copy(deep=True)

            quality_data, summary = assess_data_quality(
                data,
                request,
            )

            record.update({
                "status": "Validated",

                "expected_records": summary[
                    "expected_hourly_records"
                ],

                "loaded_records": len(data),

                "valid_actual_records": summary[
                    "valid_actual_records"
                ],

                "excluded_actual_records": summary[
                    "excluded_actual_records"
                ],

                "missing_hourly_records": summary[
                    "missing_hourly_records"
                ],

                "record_coverage_pct": summary[
                    "record_coverage_pct"
                ],

                "valid_actual_coverage_pct": summary[
                    "valid_actual_coverage_pct"
                ],

                "schema_valid": (
                    list(data.columns)
                    == expected_columns
                ),

                "chronological_order_valid": (
                    data["timestamp"]
                    .is_monotonic_increasing
                ),

                "unique_timestamps": (
                    data["timestamp"].is_unique
                ),

                "input_preserved": data.equals(original),

                "record_accounting_valid": (
                    len(quality_data) == len(data)
                    and summary["valid_actual_records"]
                    + summary["excluded_actual_records"]
                    == len(data)
                ),

                "quality_status_accounting_valid": (
                    sum(
                        summary[
                            "quality_status_distribution"
                        ].values()
                    ) == len(data)
                ),

                "memory_kib": (
                    data.memory_usage(deep=True).sum()
                    / 1024
                ),
            })

        results.append(record)

        print(
            f"[{index:02d}/{len(sample)}] "
            f"{row.building_id} | "
            f"{record['status']} | "
            f"Records: {record['loaded_records']} | "
            f"Valid actual: {record['valid_actual_records']}"
        )

    report = pd.DataFrame(results)

    loaded = report.loc[
        report["status"].eq("Validated")
    ]

    checks = {
        "Portfolio building count correct": (
            len(inventory) == 1578
        ),

        "Portfolio site count correct": (
            inventory["site_id"].nunique() == 19
        ),

        "Portfolio identifiers unique": (
            inventory["building_id"].is_unique
        ),

        "Portfolio identifier formats validated": (
            identity_count == len(inventory)
        ),

        "All site schemas validated": (
            schema_count == 19
        ),

        "Validation sample size correct": (
            len(report) == 95
        ),

        "All sites represented": (
            report["site_id"].nunique() == 19
        ),

        "Five buildings per site": (
            report.groupby("site_id")
            .size().eq(5).all()
        ),

        "Sample buildings unique": (
            report["building_id"].is_unique
        ),

        "Multiple building usage types represented": (
            report["primaryspaceusage"].nunique() > 1
        ),

        "All sampled identities validated": (
            report["identity_validated"].all()
        ),

        "Historical records available": (
            not loaded.empty
        ),

        "All loaded schemas valid": (
            loaded["schema_valid"].all()
        ),

        "Chronological ordering preserved": (
            loaded["chronological_order_valid"].all()
        ),

        "Hourly timestamps unique": (
            loaded["unique_timestamps"].all()
        ),

        "Original input records preserved": (
            loaded["input_preserved"].all()
        ),

        "Actual record accounting consistent": (
            report["record_accounting_valid"].all()
        ),

        "Quality status accounting consistent": (
            report["quality_status_accounting_valid"].all()
        ),

        "Expected hourly record count correct": (
            report["expected_records"].sum()
            == 95 * 168
        ),

        "Missing hour accounting consistent": (
            (
                report["loaded_records"]
                + report["missing_hourly_records"]
            ).eq(report["expected_records"]).all()
        ),

        "Coverage percentages within bounds": (
            report["record_coverage_pct"]
            .between(0, 100).all()
            and report["valid_actual_coverage_pct"]
            .between(0, 100).all()
        ),

        "Valid actual coverage consistent": (
            report["valid_actual_coverage_pct"]
            .le(report["record_coverage_pct"]).all()
        ),

        "Actual record totals consistent": (
            (
                report["valid_actual_records"]
                + report["excluded_actual_records"]
            ).eq(report["loaded_records"]).all()
        ),

        "Memory usage finite and non-negative": (
            np.isfinite(report["memory_kib"]).all()
            and report["memory_kib"].ge(0).all()
        ),

        "Registry version consistent": (
            report["registry_version"]
            .eq(model.registry_version).all()
        ),

        "Champion alias unchanged": (
            str(
                model.client.get_model_version_by_alias(
                    model.get_model_info()["registered_model"],
                    "champion",
                ).version
            ) == model.registry_version
        ),
    }

    print("\n" + "=" * 70)
    print("REGRESSION VALIDATION")
    print("=" * 70)

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    assert all(checks.values()), (
        "Pipeline input regression validation failed."
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = (
        REPORT_DIR
        / (
            "pipeline_input_validation_"
            f"v{model.registry_version}.csv"
        )
    )

    report.to_csv(
        report_path,
        index=False,
    )

    elapsed = perf_counter() - started

    print("\nREGRESSION SUMMARY")
    print("Registry version:", model.registry_version)
    print("Portfolio identifiers validated:", identity_count)
    print("Site schemas validated:", schema_count)
    print("Sample buildings:", len(report))
    print("Sample sites:", report["site_id"].nunique())
    print(
        "Usage types:",
        report["primaryspaceusage"].nunique()
    )
    print("Buildings with records:", len(loaded))
    print("Buildings without records:", len(report) - len(loaded))
    print("Expected records:", report["expected_records"].sum())
    print("Loaded records:", report["loaded_records"].sum())
    print("Valid actual records:", report["valid_actual_records"].sum())
    print("Excluded actual records:", report["excluded_actual_records"].sum())
    print("Missing hourly records:", report["missing_hourly_records"].sum())

    print(
        "Maximum building memory:",
        f"{report['memory_kib'].max():.2f} KiB"
    )

    print(f"Execution time: {elapsed:.2f} seconds")
    print("Report:", report_path.relative_to(PROJECT_ROOT))

    print("\n" + "=" * 70)
    print(
        f"TOTAL: {sum(checks.values())}/"
        f"{len(checks)} PASSED"
    )

    print("PIPELINE INPUT REGRESSION VALIDATION COMPLETE")

    return report


if __name__ == "__main__":
    validate_pipeline_inputs()
