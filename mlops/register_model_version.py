"""Register the validated forecasting model in MLflow."""

from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow

from mlops.mlflow_config import (
    MODEL_NAME,
    MODEL_VERSION,
    REGISTERED_MODEL_NAME,
    configure_mlflow,
)

from mlops.initialize_run import initialize_run

from mlops.initialize_registered_model import (
    initialize_registered_model,
)

from mlops.package_forecasting_model import (
    package_forecasting_model,
    validate_package,
)

from mlops.validate_model_artifacts import (
    calculate_sha256,
)


PACKAGE_ARTIFACT_PATH = "mlflow_model"


def collect_package_checksums(directory):
    """Collect checksums for every file in a model package."""

    return {
        path.relative_to(directory).as_posix():
            calculate_sha256(path)
        for path in directory.rglob("*")
        if path.is_file()
    }


from mlops.legacy_guard import ensure_legacy_v1_workflow


def register_model_version():
    """Register or retrieve the validated model version."""

    client = configure_mlflow()

    ensure_legacy_v1_workflow(
        client,
        "register_model_version",
    )

    run = initialize_run()
    registered_model = initialize_registered_model()

    run_id = run.info.run_id

    package_dir = package_forecasting_model()

    expected_checksums = collect_package_checksums(
        package_dir
    )

    existing_artifacts = client.list_artifacts(
        run_id,
        PACKAGE_ARTIFACT_PATH,
    )

    if not existing_artifacts:

        client.log_artifacts(
            run_id=run_id,
            local_dir=str(package_dir),
            artifact_path=PACKAGE_ARTIFACT_PATH,
        )

        print("MLflow model package uploaded.")

    else:

        print("Existing model package detected.")

    with TemporaryDirectory() as temp_dir:

        downloaded_package = Path(
            client.download_artifacts(
                run_id,
                PACKAGE_ARTIFACT_PATH,
                temp_dir,
            )
        )

        downloaded_checksums = collect_package_checksums(
            downloaded_package
        )

        if downloaded_checksums != expected_checksums:
            raise RuntimeError(
                "Uploaded model package checksum mismatch."
            )

        validate_package(downloaded_package)

    print("Uploaded model package integrity verified.")

    versions = client.search_model_versions(
        f"name = '{REGISTERED_MODEL_NAME}'"
    )

    matching = [
        version for version in versions
        if version.tags.get(
            "application_model_version"
        ) == MODEL_VERSION
    ]

    if len(matching) > 1:
        raise RuntimeError(
            "Duplicate application model versions detected."
        )

    if matching:

        version = matching[0]

        if version.run_id != run_id:
            raise RuntimeError(
                "Existing model version run mismatch."
            )

        print("Existing model version retrieved.")

    else:

        model_uri = (
            f"runs:/{run_id}/{PACKAGE_ARTIFACT_PATH}"
        )

        version = mlflow.register_model(
            model_uri=model_uri,
            name=registered_model.name,
            await_registration_for=120,
            tags={
                "application_model_version": MODEL_VERSION,
                "model_name": MODEL_NAME,
                "framework": "LightGBM",
                "model_flavor": "PyFunc",
                "forecast_horizon_hours": "1",
                "retraining_performed": "false",
                "deployment_scope": "Local Historical Demo",
            },
        )

        print("New model version registered.")

    version = client.get_model_version(
        REGISTERED_MODEL_NAME,
        version.version,
    )

    if version.status != "READY":
        raise RuntimeError(
            f"Model registration status: {version.status}"
        )

    client.set_tag(
        run_id,
        "model_registered",
        "true",
    )

    client.set_tag(
        run_id,
        "registry_model_name",
        REGISTERED_MODEL_NAME,
    )

    client.set_tag(
        run_id,
        "registry_model_version",
        str(version.version),
    )

    return version


if __name__ == "__main__":

    version = register_model_version()

    print("\nMODEL REGISTRATION SUMMARY")
    print(f"Registered model: {version.name}")
    print(f"Registry version: {version.version}")
    print(f"Application version: {MODEL_VERSION}")
    print(f"Run ID: {version.run_id}")
    print(f"Source: {version.source}")
    print(f"Status: {version.status}")

    print("\nMODEL VERSION REGISTRATION COMPLETE")
