"""Upload verified forecasting model artifacts to MLflow."""

from mlops.mlflow_config import (
    MODEL_DIR,
    configure_mlflow,
)

from mlops.initialize_run import initialize_run

from mlops.validate_model_artifacts import (
    validate_model_artifacts,
    calculate_sha256,
)

from pathlib import Path
from tempfile import TemporaryDirectory


ARTIFACT_PATH = "forecasting_model"


def log_model_artifacts():
    """Upload model artifacts and verify remote file integrity."""

    client = configure_mlflow()
    run = initialize_run()

    run_id = run.info.run_id

    inventory = validate_model_artifacts()

    existing = {
        Path(item.path).name: item
        for item in client.list_artifacts(
            run_id,
            ARTIFACT_PATH,
        )
        if not item.is_dir
    }

    print("\nMODEL ARTIFACT UPLOAD")

    for artifact in inventory:

        filename = artifact["filename"]
        source = MODEL_DIR / filename

        if filename in existing:

            with TemporaryDirectory() as temp_dir:

                downloaded = Path(
                    client.download_artifacts(
                        run_id,
                        f"{ARTIFACT_PATH}/{filename}",
                        temp_dir,
                    )
                )

                if calculate_sha256(downloaded) != artifact["sha256"]:
                    raise RuntimeError(
                        f"Existing artifact checksum mismatch: {filename}"
                    )

            print(f"VERIFIED EXISTING | {filename}")

        else:

            client.log_artifact(
                run_id=run_id,
                local_path=str(source),
                artifact_path=ARTIFACT_PATH,
            )

            print(f"UPLOADED | {filename}")

    stored = {
        Path(item.path).name: item
        for item in client.list_artifacts(
            run_id,
            ARTIFACT_PATH,
        )
        if not item.is_dir
    }

    expected_names = {
        item["filename"]
        for item in inventory
    }

    if set(stored) != expected_names:
        raise RuntimeError(
            "Uploaded artifact inventory mismatch."
        )

    for artifact in inventory:

        filename = artifact["filename"]

        if stored[filename].file_size != artifact["size_bytes"]:
            raise RuntimeError(
                f"Artifact size mismatch: {filename}"
            )

    client.set_tag(
        run_id,
        "model_artifacts_uploaded",
        "true",
    )

    client.set_tag(
        run_id,
        "model_artifact_count",
        str(len(inventory)),
    )

    client.set_tag(
        run_id,
        "model_artifact_path",
        ARTIFACT_PATH,
    )

    return run_id, inventory


if __name__ == "__main__":

    run_id, inventory = log_model_artifacts()

    total_bytes = sum(
        item["size_bytes"]
        for item in inventory
    )

    print("\nMODEL ARTIFACT UPLOAD SUMMARY")
    print(f"Run ID: {run_id}")
    print(f"Artifact path: {ARTIFACT_PATH}")
    print(f"Uploaded files: {len(inventory)}")
    print(f"Total size: {total_bytes / 1024**2:.4f} MiB")

    print("\nMODEL ARTIFACT UPLOAD COMPLETE")
