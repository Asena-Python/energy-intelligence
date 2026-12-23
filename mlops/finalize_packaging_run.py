"""Finalize the validated model packaging correction run."""

import hashlib

from pathlib import Path
from tempfile import TemporaryDirectory

from mlops.mlflow_config import (
    configure_mlflow,
    REGISTERED_MODEL_NAME,
    MODEL_VERSION,
    PROJECT_ROOT,
)

from mlops.initialize_packaging_run import ORIGINAL_RUN_ID
from mlops.log_portable_model import PACKAGING_RUN_ID

from mlops.log_portability_reports import (
    REPORT_NAMES,
    ARTIFACT_PATH,
)


def finalize_packaging_run():

    client = configure_mlflow()

    original = client.get_run(ORIGINAL_RUN_ID)
    packaging = client.get_run(PACKAGING_RUN_ID)

    source = client.get_model_version(
        REGISTERED_MODEL_NAME,
        "1",
    )

    target = client.get_model_version(
        REGISTERED_MODEL_NAME,
        "2",
    )

    champion = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "champion",
    )

    versions = client.search_model_versions(
        f"name = '{REGISTERED_MODEL_NAME}'"
    )

    original_snapshot = (
        dict(original.data.params),
        dict(original.data.metrics),
        dict(original.data.tags),
    )

    required_tags = [
        "portable_package_uploaded",
        "portable_package_integrity_validated",
        "portable_package_structure_validated",
        "portable_model_registered",
        "registry_portability_validated",
        "registry_validation_passed",
        "champion_alias_promoted",
        "champion_inference_validated",
        "input_schema_regression_validated",
        "multi_building_regression_validated",
        "performance_regression_validated",
        "legacy_protection_validated",
        "portability_reports_uploaded",
        "portability_report_integrity_validated",
        "portability_documentation_validated",
        "registry_metadata_finalized",
    ]

    required_version_tags = [
        "registry_portability_validated",
        "registry_validation_passed",
        "champion_alias_validated",
        "input_schema_regression_validated",
        "multi_building_regression_validated",
        "performance_regression_validated",
        "legacy_protection_validated",
        "portability_reports_uploaded",
        "portability_report_integrity_validated",
        "registry_metadata_finalized",
    ]

    artifact_directories = {
        artifact.path
        for artifact in client.list_artifacts(
            PACKAGING_RUN_ID
        )
    }

    uploaded_reports = {
        Path(artifact.path).name
        for artifact in client.list_artifacts(
            PACKAGING_RUN_ID,
            ARTIFACT_PATH,
        )
    }

    checks = {
        "Original run finished": (
            original.info.status == "FINISHED"
        ),

        "Original parameters preserved": (
            len(original.data.params) == 42
        ),

        "Original metrics preserved": (
            len(original.data.metrics) == 25
        ),

        "Packaging run eligible for finalization": (
            packaging.info.status
            in {"RUNNING", "FINISHED"}
        ),

        "Packaging stage complete": (
            (
                packaging.info.status == "RUNNING"
                and packaging.data.tags.get(
                    "packaging_status"
                ) == "registry_metadata_finalized"
            )
            or (
                packaging.info.status == "FINISHED"
                and packaging.data.tags.get(
                    "packaging_status"
                ) == "completed"
            )
        ),

        "No new training parameters": (
            len(packaging.data.params) == 0
        ),

        "No new training metrics": (
            len(packaging.data.metrics) == 0
        ),

        "Source run linkage correct": (
            packaging.data.tags.get("source_run_id")
            == ORIGINAL_RUN_ID
        ),

        "Application version correct": (
            packaging.data.tags.get(
                "application_model_version"
            ) == MODEL_VERSION
        ),

        "Packaging revision correct": (
            packaging.data.tags.get(
                "packaging_revision"
            ) == "2"
        ),

        "Both registry versions preserved": (
            {str(v.version) for v in versions}
            == {"1", "2"}
        ),

        "Source registry version ready": (
            source.status == "READY"
        ),

        "Target registry version ready": (
            target.status == "READY"
        ),

        "Source registry run correct": (
            source.run_id == ORIGINAL_RUN_ID
        ),

        "Target registry run correct": (
            target.run_id == PACKAGING_RUN_ID
        ),

        "Source lifecycle superseded": (
            source.tags.get("lifecycle_status")
            == "Superseded"
        ),

        "Target lifecycle champion": (
            target.tags.get("lifecycle_status")
            == "Champion"
        ),

        "Champion alias correct": (
            str(champion.version) == "2"
        ),

        "Required run validations recorded": (
            all(
                packaging.data.tags.get(key) == "true"
                for key in required_tags
            )
        ),

        "Required registry validations recorded": (
            all(
                target.tags.get(key) == "true"
                for key in required_version_tags
            )
        ),

        "Required artifact directories available": (
            {"mlflow_model", ARTIFACT_PATH}
            .issubset(artifact_directories)
        ),

        "Validation report inventory correct": (
            uploaded_reports == set(REPORT_NAMES)
        ),

        "Report count metadata correct": (
            packaging.data.tags.get(
                "portability_report_count"
            ) == "4"
        ),

        "No model weight changes recorded": (
            packaging.data.tags.get(
                "model_weights_changed"
            ) == "false"
        ),

        "No retraining recorded": (
            packaging.data.tags.get(
                "retraining_performed"
            ) == "false"
        ),

        "Independent environment limitation preserved": (
            packaging.data.tags.get(
                "independent_environment_validated"
            ) == "false"
        ),

        "No production deployment recorded": (
            packaging.data.tags.get(
                "production_deployed"
            ) == "false"
        ),
    }

    assert all(checks.values()), (
        "Pre-finalization validation failed: "
        + str([
            name for name, passed in checks.items()
            if not passed
        ])
    )

    # Verify the uploaded evidence against local reports.

    with TemporaryDirectory() as temp_dir:

        for name in REPORT_NAMES:

            local_path = (
                PROJECT_ROOT
                / "reports"
                / "mlops"
                / name
            )

            downloaded_path = Path(
                client.download_artifacts(
                    PACKAGING_RUN_ID,
                    f"{ARTIFACT_PATH}/{name}",
                    dst_path=temp_dir,
                )
            )

            checks[f"{name}: SHA-256 verified"] = (
                hashlib.sha256(
                    local_path.read_bytes()
                ).hexdigest()
                ==
                hashlib.sha256(
                    downloaded_path.read_bytes()
                ).hexdigest()
            )

    assert all(checks.values()), (
        "Final evidence integrity validation failed."
    )

    final_tags = {
        "packaging_status": "completed",
        "packaging_validation_status": "passed",
        "packaging_correction_completed": "true",
        "registry_metadata_finalized": "true",
        "packaging_revision": "2",
        "current_champion_version": "2",
        "documentation_validation_checks": "32",
        "report_upload_validation_checks": "30",
        "registry_metadata_validation_checks": "28",
        "input_schema_validation_checks": "26",
        "multi_building_validation_checks": "24",
        "performance_validation_checks": "24",
        "legacy_protection_validation_checks": "20",
        "independent_environment_validated": "false",
        "model_weights_changed": "false",
        "retraining_performed": "false",
        "production_deployed": "false",
        "deployment_scope": "Local Historical Demo",
    }

    if packaging.info.status == "RUNNING":

        for key, value in final_tags.items():

            client.set_tag(
                PACKAGING_RUN_ID,
                key,
                value,
            )

        updated_run = client.get_run(
            PACKAGING_RUN_ID
        )

        assert all(
            updated_run.data.tags.get(key) == value
            for key, value in final_tags.items()
        )

        assert str(
            client.get_model_version_by_alias(
                REGISTERED_MODEL_NAME,
                "champion",
            ).version
        ) == "2"

        client.set_terminated(
            PACKAGING_RUN_ID,
            status="FINISHED",
        )

    final_run = client.get_run(PACKAGING_RUN_ID)
    final_original = client.get_run(ORIGINAL_RUN_ID)

    final_champion = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "champion",
    )

    checks.update({
        "Final packaging metadata verified": (
            all(
                final_run.data.tags.get(key) == value
                for key, value in final_tags.items()
            )
        ),

        "Packaging run finished": (
            final_run.info.status == "FINISHED"
        ),

        "Packaging run end time recorded": (
            final_run.info.end_time is not None
        ),

        "Original run remains finished": (
            final_original.info.status == "FINISHED"
        ),

        "Original run metadata unchanged": (
            (
                dict(final_original.data.params),
                dict(final_original.data.metrics),
                dict(final_original.data.tags),
            ) == original_snapshot
        ),

        "Champion alias preserved": (
            str(final_champion.version) == "2"
        ),

        "Champion remains ready": (
            final_champion.status == "READY"
        ),

        "No training data added to packaging run": (
            len(final_run.data.params) == 0
            and len(final_run.data.metrics) == 0
        ),
    })

    print("=" * 70)
    print("PACKAGING RUN FINALIZATION")
    print("=" * 70)

    for name, passed in checks.items():

        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("\nFINALIZATION SUMMARY")
    print("Original run:", ORIGINAL_RUN_ID)
    print("Original run status:", final_original.info.status)
    print("Original parameters:", len(final_original.data.params))
    print("Original metrics:", len(final_original.data.metrics))

    print("\nPackaging run:", PACKAGING_RUN_ID)
    print("Packaging run status:", final_run.info.status)
    print("Packaging status:", final_run.data.tags.get(
        "packaging_status"
    ))
    print("Packaging revision: 2")
    print("Application version:", MODEL_VERSION)
    print("Champion version:", final_champion.version)
    print("Validation reports verified: 4/4")
    print("Model weights changed: False")
    print("Retraining performed: False")
    print("Independent environment validated: False")
    print("Production deployed: False")

    print("\n" + "=" * 70)

    print(
        f"TOTAL: {sum(checks.values())}"
        f"/{len(checks)} PASSED"
    )

    assert all(checks.values()), (
        "Packaging run finalization failed."
    )

    print("PACKAGING RUN FINALIZATION COMPLETE")

    return checks


if __name__ == "__main__":

    finalize_packaging_run()
