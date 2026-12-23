"""Multi-building regression validation for feature preparation."""

from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

from pipeline.config import (
    PROJECT_ROOT,
    MODEL_ALIAS,
    RISK_INVENTORY_PATH,
    EXPECTED_FEATURE_COUNT,
    EXPECTED_NUMERICAL_FEATURE_COUNT,
    EXPECTED_CATEGORICAL_FEATURE_COUNT,
)

from pipeline.contracts import PipelineRequest

from pipeline.data_loader import load_historical_data

from pipeline.data_quality import assess_data_quality

from pipeline.feature_preparation import (
    validate_model_schema,
    prepare_model_features,
    FORBIDDEN_FEATURES,
)

from pipeline.validate_inputs import (
    select_validation_buildings,
)

from mlops.registry_inference import RegistryForecaster


START_DATE = date(2017, 10, 1)
END_DATE = date(2017, 10, 7)

REPORT_DIR = PROJECT_ROOT / "reports" / "mlops"


def validate_feature_preparation():
    """Validate feature preparation across historical buildings."""

    started = perf_counter()

    model = RegistryForecaster(alias=MODEL_ALIAS)

    features, numerical, categorical = (
        validate_model_schema(model)
    )

    inventory = pd.read_parquet(
        RISK_INVENTORY_PATH,
        columns=[
            "site_id",
            "building_id",
            "primaryspaceusage",
        ],
    )

    sample = select_validation_buildings(inventory)

    results = []

    print("=" * 70)
    print("PIPELINE FEATURE PREPARATION REGRESSION")
    print("=" * 70)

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

        data = load_historical_data(
            request,
            features,
        )

        quality_data, quality_summary = (
            assess_data_quality(data, request)
        )

        original = quality_data.copy(deep=True)

        prepared, summary = prepare_model_features(
            quality_data,
            model,
        )

        reference = model.prepare_features(
            quality_data
        )

        record = {
            "site_id": row.site_id,

            "building_id": row.building_id,

            "primaryspaceusage": row.primaryspaceusage,

            "registry_version": model.registry_version,

            "input_records": len(quality_data),

            "prepared_records": len(prepared),

            "valid_actual_records": quality_summary[
                "valid_actual_records"
            ],

            "excluded_actual_records": quality_summary[
                "excluded_actual_records"
            ],

            "feature_count": prepared.shape[1],

            "numerical_feature_count": len(numerical),

            "categorical_feature_count": len(categorical),

            "feature_order_valid": (
                list(prepared.columns) == features
            ),

            "index_preserved": (
                prepared.index.equals(quality_data.index)
            ),

            "input_preserved": (
                quality_data.equals(original)
            ),

            "registry_equivalent": (
                prepared.equals(reference)
            ),

            "numerical_types_valid": (
                all(
                    prepared[column].dtype
                    == np.dtype("float64")
                    for column in numerical
                )
            ),

            "categorical_types_valid": (
                all(
                    pd.api.types.is_object_dtype(
                        prepared[column]
                    )
                    for column in categorical
                )
            ),

            "missing_feature_values": summary[
                "missing_feature_values"
            ],

            "records_with_missing_features": summary[
                "records_with_missing_features"
            ],

            "features_with_missing_values": summary[
                "features_with_missing_values"
            ],

            "missing_value_accounting_valid": (
                summary["missing_feature_values"]
                == int(prepared.isna().sum().sum())
            ),

            "infinite_values_remaining": int(
                np.isinf(
                    prepared[numerical].to_numpy()
                ).sum()
            ),

            "forbidden_features_detected": len(
                FORBIDDEN_FEATURES.intersection(
                    prepared.columns
                )
            ),

            "records_dropped": (
                len(quality_data) - len(prepared)
            ),

            "feature_regeneration_performed": summary[
                "feature_regeneration_performed"
            ],

            "prepared_memory_kib": (
                prepared.memory_usage(deep=True).sum()
                / 1024
            ),
        }

        results.append(record)

        print(
            f"[{index:02d}/{len(sample)}] "
            f"{row.building_id} | "
            f"Records: {len(prepared)} | "
            f"Missing values: "
            f"{record['missing_feature_values']} | "
            f"Equivalent: {record['registry_equivalent']}"
        )

    report = pd.DataFrame(results)

    checks = {
        "Registry version correct": (
            model.registry_version == "2"
        ),

        "Sample building count correct": (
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

        "Multiple usage categories represented": (
            report["primaryspaceusage"].nunique() > 1
        ),

        "Input record count correct": (
            report["input_records"].sum() == 15960
        ),

        "Prepared record count correct": (
            report["prepared_records"].sum() == 15960
        ),

        "Per-building record counts preserved": (
            report["input_records"]
            .eq(report["prepared_records"]).all()
        ),

        "Feature counts correct": (
            report["feature_count"]
            .eq(EXPECTED_FEATURE_COUNT).all()
        ),

        "Numerical feature counts correct": (
            report["numerical_feature_count"]
            .eq(EXPECTED_NUMERICAL_FEATURE_COUNT).all()
        ),

        "Categorical feature counts correct": (
            report["categorical_feature_count"]
            .eq(EXPECTED_CATEGORICAL_FEATURE_COUNT).all()
        ),

        "Feature order preserved": (
            report["feature_order_valid"].all()
        ),

        "Record indices preserved": (
            report["index_preserved"].all()
        ),

        "Original inputs unchanged": (
            report["input_preserved"].all()
        ),

        "Registry preparation equivalent": (
            report["registry_equivalent"].all()
        ),

        "Numerical types valid": (
            report["numerical_types_valid"].all()
        ),

        "Categorical types valid": (
            report["categorical_types_valid"].all()
        ),

        "Missing value accounting correct": (
            report["missing_value_accounting_valid"].all()
        ),

        "Missing record counts within bounds": (
            report["records_with_missing_features"]
            .ge(0).all()
            and report["records_with_missing_features"]
            .le(report["prepared_records"]).all()
        ),

        "No infinite feature values": (
            report["infinite_values_remaining"].eq(0).all()
        ),

        "No forbidden model features": (
            report["forbidden_features_detected"].eq(0).all()
        ),

        "No records dropped": (
            report["records_dropped"].eq(0).all()
        ),

        "No feature regeneration": (
            not report["feature_regeneration_performed"].any()
        ),

        "Actual record accounting preserved": (
            (
                report["valid_actual_records"]
                + report["excluded_actual_records"]
            ).eq(report["input_records"]).all()
        ),

        "Memory usage finite and positive": (
            np.isfinite(report["prepared_memory_kib"]).all()
            and report["prepared_memory_kib"].gt(0).all()
        ),

        "Registry version consistent": (
            report["registry_version"]
            .eq(model.registry_version).all()
        ),

        "Champion alias unchanged": (
            str(
                model.client.get_model_version_by_alias(
                    model.get_model_info()["registered_model"],
                    MODEL_ALIAS,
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
        "Feature preparation regression failed."
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = (
        REPORT_DIR
        / (
            "pipeline_feature_validation_"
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
    print("Sample buildings:", len(report))
    print("Sample sites:", report["site_id"].nunique())
    print("Usage types:", report["primaryspaceusage"].nunique())
    print("Input records:", report["input_records"].sum())
    print("Prepared records:", report["prepared_records"].sum())
    print("Features:", len(features))
    print("Numerical features:", len(numerical))
    print("Categorical features:", len(categorical))

    print(
        "Valid actual records:",
        report["valid_actual_records"].sum()
    )

    print(
        "Excluded actual records:",
        report["excluded_actual_records"].sum()
    )

    print(
        "Missing feature values:",
        report["missing_feature_values"].sum()
    )

    print(
        "Records with missing features:",
        report["records_with_missing_features"].sum()
    )

    print(
        "Buildings with missing features:",
        report["missing_feature_values"].gt(0).sum()
    )

    print(
        "Infinite values remaining:",
        report["infinite_values_remaining"].sum()
    )

    print(
        "Records dropped:",
        report["records_dropped"].sum()
    )

    print(
        "Registry-equivalent buildings:",
        report["registry_equivalent"].sum()
    )

    print(
        "Maximum prepared memory:",
        f"{report['prepared_memory_kib'].max():.2f} KiB"
    )

    print(f"Execution time: {elapsed:.2f} seconds")

    print(
        "Report:",
        report_path.relative_to(PROJECT_ROOT)
    )

    print("\n" + "=" * 70)

    print(
        f"TOTAL: {sum(checks.values())}/"
        f"{len(checks)} PASSED"
    )

    print("FEATURE PREPARATION REGRESSION COMPLETE")

    return report


if __name__ == "__main__":
    validate_feature_preparation()
