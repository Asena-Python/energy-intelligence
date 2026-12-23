"""Upload and verify MLOps validation reports in MLflow."""

import hashlib

from pathlib import Path
from tempfile import TemporaryDirectory

from mlops.mlflow_config import (
    PROJECT_ROOT,
    configure_mlflow,
)

from mlops.initialize_run import initialize_run


ARTIFACT_PATH = "mlops_validation"

REQUIRED_REPORTS = (
    "mlops_architecture.md",
    "mlflow_integration_report.md",
    "multi_building_inference_validation.csv",
    "inference_performance_validation.csv",
    "model_loading_performance.csv",
    "registry_integration_validation.json",
)


def calculate_sha256(path):
    """Calculate file integrity checksum."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def log_validation_reports():
    """Upload reports and verify downloaded artifacts."""

    client = configure_mlflow()

    run = initialize_run()
    run_id = run.info.run_id

    report_dir = PROJECT_ROOT / "reports" / "mlops"

    inventory = {}

    for filename in REQUIRED_REPORTS:

        path = report_dir / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size == 0:
            raise ValueError(f"Empty report: {filename}")

        inventory[filename] = {
            "path": path,
            "size_bytes": path.stat().st_size,
            "sha256": calculate_sha256(path),
        }

    existing = {
        item.path.split("/")[-1]: item
        for item in client.list_artifacts(
            run_id,
            ARTIFACT_PATH,
        )
        if not item.is_dir
    }

    print("\nMLFLOW VALIDATION REPORT UPLOAD")
    print("=" * 70)

    for filename, metadata in inventory.items():

        if filename in existing:

            with TemporaryDirectory() as temp_dir:

                downloaded = Path(
                    client.download_artifacts(
                        run_id,
                        f"{ARTIFACT_PATH}/{filename}",
                        temp_dir,
                    )
                )

                if (
                    calculate_sha256(downloaded)
                    != metadata["sha256"]
                ):
                    raise RuntimeError(
                        f"Existing artifact mismatch: {filename}"
                    )

            print(f"EXISTS | {filename}")

        else:

            client.log_artifact(
                run_id,
                local_path=str(metadata["path"]),
                artifact_path=ARTIFACT_PATH,
            )

            print(f"UPLOAD | {filename}")

    stored = {
        item.path.split("/")[-1]: item
        for item in client.list_artifacts(
            run_id,
            ARTIFACT_PATH,
        )
        if not item.is_dir
    }

    checks = {
        "All required local reports available": (
            len(inventory) == 6
        ),

        "All local reports non-empty": (
            all(
                item["size_bytes"] > 0
                for item in inventory.values()
            )
        ),

        "All six reports uploaded": (
            len(stored) == 6
        ),

        "Stored report inventory matches": (
            set(stored) == set(REQUIRED_REPORTS)
        ),
    }

    with TemporaryDirectory() as temp_dir:

        downloaded_dir = Path(
            client.download_artifacts(
                run_id,
                ARTIFACT_PATH,
                temp_dir,
            )
        )

        for filename, metadata in inventory.items():

            downloaded = downloaded_dir / filename

            checks[f"Downloaded file exists: {filename}"] = (
                downloaded.is_file()
            )

            checks[f"File size matches: {filename}"] = (
                downloaded.is_file()
                and downloaded.stat().st_size
                == metadata["size_bytes"]
            )

            checks[f"SHA-256 matches: {filename}"] = (
                downloaded.is_file()
                and calculate_sha256(downloaded)
                == metadata["sha256"]
            )

    checks["Original tracking run preserved"] = (
        client.get_run(run_id).info.run_id == run_id
    )

    checks["Model registry validation preserved"] = (
        client.get_run(run_id).data.tags.get(
            "registry_integration_validated"
        ) == "true"
    )

    checks["Original parameter count preserved"] = (
        len(client.get_run(run_id).data.params) == 42
    )

    checks["Original metric count preserved"] = (
        len(client.get_run(run_id).data.metrics) == 25
    )

    assert all(checks.values()), (
        "Validation report upload verification failed."
    )

    tags = {
        "mlops_validation_reports_uploaded": "true",
        "mlops_validation_report_count": "6",
        "mlops_validation_report_path": ARTIFACT_PATH,
        "mlops_documentation_validated": "true",
        "mlops_report_integrity_validated": "true",
    }

    for key, value in tags.items():

        client.set_tag(
            run_id,
            key,
            value,
        )

    updated_run = client.get_run(run_id)

    checks["Validation upload metadata preserved"] = (
        all(
            updated_run.data.tags.get(key) == value
            for key, value in tags.items()
        )
    )

    print("\n" + "=" * 70)
    print("VALIDATION REPORT INTEGRITY CHECKS")
    print("=" * 70)

    for name, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'} | {name}"
        )

    print("\nUPLOAD SUMMARY")
    print(f"Run ID: {run_id}")
    print(f"Artifact directory: {ARTIFACT_PATH}")
    print(f"Uploaded reports: {len(stored)}")

    total_bytes = sum(
        item["size_bytes"]
        for item in inventory.values()
    )

    print(
        f"Total report size: "
        f"{total_bytes / 1024:.2f} KiB"
    )

    print("Checksum algorithm: SHA-256")

    print("\n" + "=" * 70)

    print(
        f"TOTAL: {sum(checks.values())}"
        f"/{len(checks)} PASSED"
    )

    assert all(checks.values()), (
        "Final report metadata validation failed."
    )

    print("MLFLOW VALIDATION REPORT UPLOAD COMPLETE")

    return checks


if __name__ == "__main__":
    log_validation_reports()
