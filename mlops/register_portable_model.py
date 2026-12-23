"""Register the portable forecasting model revision."""

import mlflow

from mlops.mlflow_config import (
    configure_mlflow,
    REGISTERED_MODEL_NAME,
    MODEL_NAME,
    MODEL_VERSION,
)

from mlops.initialize_packaging_run import (
    ORIGINAL_RUN_ID,
)

from mlops.log_portable_model import (
    PACKAGING_RUN_ID,
    ARTIFACT_PATH,
)

from mlops.package_portable_model import (
    PACKAGING_REVISION,
)


def register_portable_model():
    """Register packaging revision 2 without changing the alias."""

    client = configure_mlflow()

    run = client.get_run(PACKAGING_RUN_ID)

    original_run = client.get_run(ORIGINAL_RUN_ID)

    original_version = client.get_model_version(
        REGISTERED_MODEL_NAME,
        "1",
    )

    champion = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "champion",
    )

    assert run.info.status == "RUNNING"
    assert original_run.info.status == "FINISHED"
    assert original_version.status == "READY"
    assert original_version.run_id == ORIGINAL_RUN_ID
    assert str(champion.version) == "1"

    required_tags = (
        "portable_package_uploaded",
        "portable_package_integrity_validated",
        "portable_package_structure_validated",
    )

    for tag in required_tags:
        assert run.data.tags.get(tag) == "true", (
            f"Required validation missing: {tag}"
        )

    versions = client.search_model_versions(
        f"name = '{REGISTERED_MODEL_NAME}'"
    )

    matching = [
        version for version in versions
        if version.tags.get("application_model_version")
        == MODEL_VERSION
        and version.tags.get("packaging_revision")
        == str(PACKAGING_REVISION)
    ]

    if len(matching) > 1:
        raise RuntimeError(
            "Duplicate packaging revisions detected."
        )

    model_uri = (
        f"runs:/{PACKAGING_RUN_ID}/{ARTIFACT_PATH}"
    )

    if matching:

        version = matching[0]

        assert version.run_id == PACKAGING_RUN_ID

        print("Existing portable model version retrieved.")

    else:

        assert len(versions) == 1, (
            "Unexpected registry versions detected."
        )

        version = mlflow.register_model(
            model_uri=model_uri,
            name=REGISTERED_MODEL_NAME,
            await_registration_for=120,
            tags={
                "application_model_version": MODEL_VERSION,
                "packaging_revision": str(PACKAGING_REVISION),
                "model_name": MODEL_NAME,
                "framework": "LightGBM",
                "model_flavor": "PyFunc",
                "forecast_horizon_hours": "1",
                "input_features": "47",
                "numerical_features": "43",
                "categorical_features": "4",
                "target": "electricity_kwh",
                "source_registry_version": "1",
                "source_run_id": ORIGINAL_RUN_ID,
                "retraining_performed": "false",
                "model_weights_changed": "false",
                "artifact_integrity_validated": "true",
                "local_portability_validated": "true",
                "registry_portability_validated": "false",
                "production_deployed": "false",
                "deployment_scope": "Local Historical Demo",
                "lifecycle_status": "Candidate",
            },
        )

        print("Portable model version registered.")

    version = client.get_model_version(
        REGISTERED_MODEL_NAME,
        version.version,
    )

    assert str(version.version) == "2"
    assert version.status == "READY"
    assert version.run_id == PACKAGING_RUN_ID

    description = (
        "Portable packaging revision 2 of the original "
        "LightGBM_Optimized forecasting model.\n\n"
        "Application model version: 1.0.0\n"
        "Forecast horizon: 1 hour\n"
        "Input features: 47\n"
        "Target: electricity_kwh\n\n"
        "Corrects the Python package import structure "
        "identified during isolated portability testing.\n\n"
        "Original model weights and inference artifacts "
        "are preserved. No retraining was performed.\n\n"
        f"Original evaluation run: {ORIGINAL_RUN_ID}\n"
        "Source registry version: 1\n\n"
        "Local package portability and uploaded artifact "
        "integrity have been validated.\n\n"
        "Registry portability validation and alias "
        "promotion are pending.\n\n"
        "Intended for historical energy forecasting, "
        "anomaly detection and inspection prioritization.\n"
        "Not deployed to production."
    )

    client.update_model_version(
        name=REGISTERED_MODEL_NAME,
        version=version.version,
        description=description,
    )

    run_tags = {
        "portable_model_registered": "true",
        "registry_model_name": REGISTERED_MODEL_NAME,
        "registry_model_version": str(version.version),
        "packaging_status": "model_registered",
    }

    for key, value in run_tags.items():

        client.set_tag(
            PACKAGING_RUN_ID,
            key,
            value,
        )

    version = client.get_model_version(
        REGISTERED_MODEL_NAME,
        version.version,
    )

    updated_run = client.get_run(PACKAGING_RUN_ID)

    current_champion = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "champion",
    )

    versions = client.search_model_versions(
        f"name = '{REGISTERED_MODEL_NAME}'"
    )

    preserved_original = client.get_model_version(
        REGISTERED_MODEL_NAME,
        "1",
    )

    preserved_run = client.get_run(ORIGINAL_RUN_ID)

    checks = {
        "Registry version 2 available": (
            str(version.version) == "2"
        ),

        "Registry status ready": (
            version.status == "READY"
        ),

        "Packaging run association correct": (
            version.run_id == PACKAGING_RUN_ID
        ),

        "Application version preserved": (
            version.tags.get("application_model_version")
            == MODEL_VERSION
        ),

        "Packaging revision correct": (
            version.tags.get("packaging_revision")
            == str(PACKAGING_REVISION)
        ),

        "Source registry version preserved": (
            version.tags.get("source_registry_version")
            == "1"
        ),

        "Original evaluation run linked": (
            version.tags.get("source_run_id")
            == ORIGINAL_RUN_ID
        ),

        "Input feature count preserved": (
            version.tags.get("input_features") == "47"
        ),

        "Forecast horizon preserved": (
            version.tags.get("forecast_horizon_hours")
            == "1"
        ),

        "Target preserved": (
            version.tags.get("target")
            == "electricity_kwh"
        ),

        "Artifact integrity documented": (
            version.tags.get("artifact_integrity_validated")
            == "true"
        ),

        "Local portability documented": (
            version.tags.get("local_portability_validated")
            == "true"
        ),

        "Registry portability pending": (
            version.tags.get("registry_portability_validated")
            == "false"
        ),

        "Candidate lifecycle status": (
            version.tags.get("lifecycle_status")
            == "Candidate"
        ),

        "Model description preserved": (
            version.description == description
        ),

        "Exactly two registry versions": (
            len(versions) == 2
        ),

        "Original registry version ready": (
            preserved_original.status == "READY"
        ),

        "Original registry source preserved": (
            preserved_original.run_id == ORIGINAL_RUN_ID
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

        "Champion alias unchanged": (
            str(current_champion.version) == "1"
        ),

        "Packaging run remains active": (
            updated_run.info.status == "RUNNING"
        ),

        "Registration metadata preserved": (
            all(
                updated_run.data.tags.get(key) == value
                for key, value in run_tags.items()
            )
        ),

        "No retraining performed": (
            version.tags.get("retraining_performed")
            == "false"
        ),

        "Model weights unchanged documented": (
            version.tags.get("model_weights_changed")
            == "false"
        ),

        "Production deployment not claimed": (
            version.tags.get("production_deployed")
            == "false"
        ),
    }

    print("\n" + "=" * 65)
    print("PORTABLE MODEL REGISTRATION VALIDATION")
    print("=" * 65)

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("\nREGISTRATION SUMMARY")
    print("Registered model:", REGISTERED_MODEL_NAME)
    print("Registry version:", version.version)
    print("Registry status:", version.status)
    print("Application version:", MODEL_VERSION)
    print("Packaging revision:", PACKAGING_REVISION)
    print("Packaging run ID:", PACKAGING_RUN_ID)
    print("Original run ID:", ORIGINAL_RUN_ID)
    print("Registry versions:", len(versions))
    print("Champion version:", current_champion.version)
    print("Lifecycle status: Candidate")
    print("Retraining performed: False")

    print("\n" + "=" * 65)

    print(
        f"TOTAL: {sum(checks.values())}"
        f"/{len(checks)} PASSED"
    )

    assert all(checks.values()), (
        "Portable model registration validation failed."
    )

    print("PORTABLE MODEL REGISTRATION COMPLETE")

    return version


if __name__ == "__main__":

    register_portable_model()
