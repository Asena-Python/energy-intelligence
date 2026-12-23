"""Record successful registry portability validation."""

from mlops.mlflow_config import (
    configure_mlflow,
    REGISTERED_MODEL_NAME,
    MODEL_VERSION,
)

from mlops.initialize_packaging_run import (
    ORIGINAL_RUN_ID,
)

from mlops.log_portable_model import (
    PACKAGING_RUN_ID,
)

from mlops.validate_registry_portability import (
    validate_registry_portability,
)


REGISTRY_VERSION = "2"


def log_portability_validation():

    client = configure_mlflow()

    version = client.get_model_version(
        REGISTERED_MODEL_NAME,
        REGISTRY_VERSION,
    )

    run = client.get_run(PACKAGING_RUN_ID)

    original_run = client.get_run(ORIGINAL_RUN_ID)

    champion = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "champion",
    )

    assert version.status == "READY"
    assert version.run_id == PACKAGING_RUN_ID
    assert run.info.status == "RUNNING"
    assert original_run.info.status == "FINISHED"
    assert str(champion.version) == "1"

    assert version.tags.get(
        "application_model_version"
    ) == MODEL_VERSION

    assert version.tags.get(
        "packaging_revision"
    ) == "2"

    assert version.tags.get(
        "artifact_integrity_validated"
    ) == "true"

    # Revalidate before recording successful metadata.
    validate_registry_portability()

    version_tags = {
        "registry_portability_validated": "true",
        "registry_validation_passed": "true",
        "portability_validation_checks": "18",
        "portability_validation_records": "2208",
        "portability_validation_scope": (
            "Isolated Python process"
        ),
        "project_source_dependency": "false",
        "independent_environment_validated": "false",
        "lifecycle_status": "Validated Candidate",
    }

    run_tags = {
        "registry_portability_validated": "true",
        "registry_validation_passed": "true",
        "portability_validation_checks": "18",
        "portability_validation_records": "2208",
        "packaging_status": "registry_validated",
        "project_source_dependency": "false",
        "independent_environment_validated": "false",
    }

    for key, value in version_tags.items():

        client.set_model_version_tag(
            REGISTERED_MODEL_NAME,
            REGISTRY_VERSION,
            key,
            value,
        )

    for key, value in run_tags.items():

        client.set_tag(
            PACKAGING_RUN_ID,
            key,
            value,
        )

    description = (
        "Portable packaging revision 2 of the original "
        "LightGBM_Optimized forecasting model.\n\n"
        "Application model version: 1.0.0\n"
        "Forecast horizon: 1 hour\n"
        "Input features: 47\n"
        "Target: electricity_kwh\n\n"
        "Python package import structure corrected.\n"
        "Original model weights preserved.\n"
        "No retraining performed.\n\n"
        f"Original evaluation run: {ORIGINAL_RUN_ID}\n"
        "Source registry version: 1\n\n"
        "Local package portability: PASSED.\n"
        "Uploaded artifact integrity: PASSED.\n"
        "Isolated registry portability: 18/18 PASSED.\n"
        "Historical validation records: 2208.\n\n"
        "Prediction consistency verified against the "
        "original forecasting model.\n\n"
        "Lifecycle status: Validated Candidate.\n"
        "Champion alias promotion pending.\n\n"
        "Independent environment recreation, Docker "
        "and production deployment remain unvalidated."
    )

    client.update_model_version(
        name=REGISTERED_MODEL_NAME,
        version=REGISTRY_VERSION,
        description=description,
    )

    updated_version = client.get_model_version(
        REGISTERED_MODEL_NAME,
        REGISTRY_VERSION,
    )

    updated_run = client.get_run(PACKAGING_RUN_ID)

    preserved_run = client.get_run(ORIGINAL_RUN_ID)

    preserved_version = client.get_model_version(
        REGISTERED_MODEL_NAME,
        "1",
    )

    current_champion = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "champion",
    )

    checks = {
        "Registry version correct": (
            str(updated_version.version) == "2"
        ),

        "Registry version ready": (
            updated_version.status == "READY"
        ),

        "Registry validation tags preserved": (
            all(
                updated_version.tags.get(key) == value
                for key, value in version_tags.items()
            )
        ),

        "Packaging run tags preserved": (
            all(
                updated_run.data.tags.get(key) == value
                for key, value in run_tags.items()
            )
        ),

        "Model description updated": (
            updated_version.description == description
        ),

        "Validated candidate status": (
            updated_version.tags.get("lifecycle_status")
            == "Validated Candidate"
        ),

        "Application version preserved": (
            updated_version.tags.get(
                "application_model_version"
            ) == MODEL_VERSION
        ),

        "Packaging revision preserved": (
            updated_version.tags.get(
                "packaging_revision"
            ) == "2"
        ),

        "Packaging run remains active": (
            updated_run.info.status == "RUNNING"
        ),

        "Original run remains finished": (
            preserved_run.info.status == "FINISHED"
        ),

        "Original parameters preserved": (
            preserved_run.data.params
            == original_run.data.params
            and len(preserved_run.data.params) == 42
        ),

        "Original metrics preserved": (
            preserved_run.data.metrics
            == original_run.data.metrics
            and len(preserved_run.data.metrics) == 25
        ),

        "Original registry version preserved": (
            preserved_version.status == "READY"
            and preserved_version.run_id == ORIGINAL_RUN_ID
        ),

        "Champion alias unchanged": (
            str(current_champion.version) == "1"
        ),

        "No retraining performed": (
            updated_version.tags.get(
                "retraining_performed"
            ) == "false"
        ),

        "Production deployment not claimed": (
            updated_version.tags.get(
                "production_deployed"
            ) == "false"
        ),

        "Environment limitation documented": (
            updated_version.tags.get(
                "independent_environment_validated"
            ) == "false"
        ),
    }

    print("\n" + "=" * 65)
    print("PORTABILITY VALIDATION METADATA")
    print("=" * 65)

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("\nVALIDATION METADATA SUMMARY")
    print("Registry version:", updated_version.version)
    print("Registry status:", updated_version.status)
    print("Lifecycle status: Validated Candidate")
    print("Registry portability validated: True")
    print("Champion version:", current_champion.version)
    print("Retraining performed: False")

    print("\n" + "=" * 65)

    print(
        f"TOTAL: {sum(checks.values())}"
        f"/{len(checks)} PASSED"
    )

    assert all(checks.values()), (
        "Portability metadata validation failed."
    )

    print("PORTABILITY VALIDATION METADATA COMPLETE")

    return checks


if __name__ == "__main__":

    log_portability_validation()
