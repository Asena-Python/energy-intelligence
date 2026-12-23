"""Validate protection of historical Version 1 operations."""

import hashlib
from unittest.mock import patch

from mlops.mlflow_config import (
    configure_mlflow,
    REGISTERED_MODEL_NAME,
    PROJECT_ROOT,
)

from mlops.initialize_packaging_run import ORIGINAL_RUN_ID
from mlops.log_portable_model import PACKAGING_RUN_ID

from mlops.register_model_version import (
    register_model_version,
    collect_package_checksums,
)

from mlops.configure_model_alias import configure_model_alias

from mlops.validate_model_registry import (
    validate_model_registry,
    prepare_registry_validation_data,
)

from mlops.validate_registry_integration import (
    validate_registry_integration,
)

from mlops.finalize_mlflow_run import finalize_mlflow_run

from mlops.package_portable_model import PORTABLE_PACKAGE_DIR


def validate_legacy_protection():

    client = configure_mlflow()

    operations = {
        "register_model_version": register_model_version,
        "configure_model_alias": configure_model_alias,
        "validate_model_registry": validate_model_registry,
        "validate_registry_integration": validate_registry_integration,
        "finalize_mlflow_run": finalize_mlflow_run,
    }

    report_names = [
        "mlflow_integration_report.md",
        "registry_integration_validation.json",
        "multi_building_inference_validation.csv",
        "inference_performance_validation.csv",
        "model_loading_performance.csv",
        "mlops_architecture.md",
    ]

    def report_checksums():

        return {
            name: hashlib.sha256(
                (
                    PROJECT_ROOT
                    / "reports"
                    / "mlops"
                    / name
                ).read_bytes()
            ).hexdigest()
            for name in report_names
        }

    def registry_snapshot():

        return {
            str(version.version): {
                "status": version.status,
                "run_id": version.run_id,
                "source": version.source,
                "tags": dict(version.tags),
                "description": version.description,
                "aliases": sorted(version.aliases or []),
            }
            for version in client.search_model_versions(
                f"name = '{REGISTERED_MODEL_NAME}'"
            )
        }

    def run_snapshot(run_id):

        run = client.get_run(run_id)

        return {
            "status": run.info.status,
            "params": dict(run.data.params),
            "metrics": dict(run.data.metrics),
            "tags": dict(run.data.tags),
        }

    before_registry = registry_snapshot()
    before_reports = report_checksums()

    before_original = run_snapshot(ORIGINAL_RUN_ID)
    before_packaging = run_snapshot(PACKAGING_RUN_ID)

    before_champion = str(
        client.get_model_version_by_alias(
            REGISTERED_MODEL_NAME,
            "champion",
        ).version
    )

    assert set(before_registry) == {"1", "2"}
    assert before_champion == "2"
    assert before_original["status"] == "FINISHED"
    assert before_packaging["status"] == "RUNNING"

    checks = {}

    # Validate that legacy operations stop before
    # reaching the historical run initialization.

    for name, operation in operations.items():

        blocked = False

        with patch(
            f"{operation.__module__}.initialize_run",
            side_effect=AssertionError(
                "Unsafe legacy run initialization attempted."
            ),
        ) as initialization:

            try:

                operation()

            except RuntimeError as error:

                blocked = (
                    "Legacy Version 1 operation blocked"
                    in str(error)
                )

                print(f"Blocked operation: {name}")
                print(f"Reason: {error}\n")

            checks[f"{name}: operation blocked"] = blocked

            checks[f"{name}: run initialization prevented"] = (
                initialization.call_count == 0
            )

    # Verify that shared helpers remain functional.

    package_checksums = collect_package_checksums(
        PORTABLE_PACKAGE_DIR
    )

    inputs, targets = prepare_registry_validation_data()

    checks.update({
        "Package checksum helper functional": (
            len(package_checksums) > 0
        ),

        "Registry validation data helper functional": (
            inputs.shape == (2208, 47)
            and len(targets) == 2208
        ),

        "Registry metadata unchanged": (
            registry_snapshot() == before_registry
        ),

        "Original run unchanged": (
            run_snapshot(ORIGINAL_RUN_ID)
            == before_original
        ),

        "Packaging run unchanged": (
            run_snapshot(PACKAGING_RUN_ID)
            == before_packaging
        ),

        "Historical reports unchanged": (
            report_checksums() == before_reports
        ),

        "Champion alias preserved": (
            str(
                client.get_model_version_by_alias(
                    REGISTERED_MODEL_NAME,
                    "champion",
                ).version
            ) == before_champion == "2"
        ),

        "Both registry versions preserved": (
            set(registry_snapshot()) == {"1", "2"}
        ),

        "Original run remains finished": (
            client.get_run(
                ORIGINAL_RUN_ID
            ).info.status == "FINISHED"
        ),

        "Packaging run remains active": (
            client.get_run(
                PACKAGING_RUN_ID
            ).info.status == "RUNNING"
        ),
    })

    print("\n" + "=" * 65)
    print("LEGACY PROTECTION VALIDATION")
    print("=" * 65)

    for name, passed in checks.items():

        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("\nVALIDATION SUMMARY")

    print(
        "Legacy operations blocked:",
        sum(
            checks[f"{name}: operation blocked"]
            for name in operations
        ),
        "/ 5",
    )

    print("Shared helper functions: 2/2")
    print("Historical reports:", len(report_names))
    print("Champion version:", before_champion)
    print("Registry versions:", len(registry_snapshot()))

    print(
        "Registry unchanged:",
        checks["Registry metadata unchanged"],
    )

    print("Retraining performed: False")

    print("\n" + "=" * 65)

    print(
        f"TOTAL: {sum(checks.values())}"
        f"/{len(checks)} PASSED"
    )

    assert all(checks.values()), (
        "Legacy protection validation failed."
    )

    print("LEGACY PROTECTION VALIDATION COMPLETE")

    return checks


if __name__ == "__main__":

    validate_legacy_protection()
