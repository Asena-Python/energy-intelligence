"""Upload and verify the portable MLflow model package."""

from pathlib import Path
from tempfile import TemporaryDirectory

from mlops.mlflow_config import (
    configure_mlflow,
    REGISTERED_MODEL_NAME,
    MODEL_VERSION,
)

from mlops.initialize_packaging_run import (
    ORIGINAL_RUN_ID,
)

from mlops.package_portable_model import (
    PORTABLE_PACKAGE_DIR,
    PACKAGING_REVISION,
    validate_portable_structure,
)

from mlops.package_forecasting_model import (
    validate_package,
)

from mlops.register_model_version import (
    collect_package_checksums,
)


PACKAGING_RUN_ID = "b5f47cd05ff743a78d7daee132129f3c"

ARTIFACT_PATH = "mlflow_model"


def log_portable_model():
    """Upload the portable package and verify its integrity."""

    client = configure_mlflow()

    run = client.get_run(PACKAGING_RUN_ID)

    original_run = client.get_run(ORIGINAL_RUN_ID)

    champion = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "champion",
    )

    assert run.info.status == "RUNNING"
    assert original_run.info.status == "FINISHED"
    assert str(champion.version) == "1"

    assert run.data.tags.get(
        "source_run_id"
    ) == ORIGINAL_RUN_ID

    assert run.data.tags.get(
        "packaging_revision"
    ) == str(PACKAGING_REVISION)

    assert run.data.tags.get(
        "application_model_version"
    ) == MODEL_VERSION

    assert PORTABLE_PACKAGE_DIR.is_dir()

    expected_checksums = collect_package_checksums(
        PORTABLE_PACKAGE_DIR
    )

    assert expected_checksums

    local_size = sum(
        path.stat().st_size
        for path in PORTABLE_PACKAGE_DIR.rglob("*")
        if path.is_file()
    )

    existing_artifacts = client.list_artifacts(
        PACKAGING_RUN_ID,
        ARTIFACT_PATH,
    )

    if not existing_artifacts:

        client.log_artifacts(
            run_id=PACKAGING_RUN_ID,
            local_dir=str(PORTABLE_PACKAGE_DIR),
            artifact_path=ARTIFACT_PATH,
        )

        print("Portable model package uploaded.")

    else:

        print("Existing portable package detected.")

    with TemporaryDirectory(
        prefix="portable_upload_validation_"
    ) as temp_dir:

        downloaded_package = Path(
            client.download_artifacts(
                PACKAGING_RUN_ID,
                ARTIFACT_PATH,
                temp_dir,
            )
        )

        downloaded_checksums = collect_package_checksums(
            downloaded_package
        )

        downloaded_size = sum(
            path.stat().st_size
            for path in downloaded_package.rglob("*")
            if path.is_file()
        )

        assert downloaded_checksums == expected_checksums, (
            "Uploaded package checksum mismatch."
        )

        structure_checks = validate_portable_structure(
            downloaded_package
        )

        package_checks = validate_package(
            downloaded_package
        )

        checks = {
            "Packaging run available": (
                run is not None
            ),

            "Separate packaging run": (
                PACKAGING_RUN_ID != ORIGINAL_RUN_ID
            ),

            "Package downloaded successfully": (
                downloaded_package.is_dir()
            ),

            "File inventory preserved": (
                set(downloaded_checksums)
                == set(expected_checksums)
            ),

            "File count preserved": (
                len(downloaded_checksums)
                == len(expected_checksums)
            ),

            "All SHA-256 checksums match": (
                downloaded_checksums
                == expected_checksums
            ),

            "Package size preserved": (
                downloaded_size == local_size
            ),

            "Portable structure validated": (
                all(structure_checks.values())
            ),

            "Model package validated": (
                all(package_checks.values())
            ),

            "Original run remains finished": (
                client.get_run(
                    ORIGINAL_RUN_ID
                ).info.status == "FINISHED"
            ),

            "Original parameters preserved": (
                len(client.get_run(
                    ORIGINAL_RUN_ID
                ).data.params) == 42
            ),

            "Original metrics preserved": (
                len(client.get_run(
                    ORIGINAL_RUN_ID
                ).data.metrics) == 25
            ),

            "Champion alias unchanged": (
                str(
                    client.get_model_version_by_alias(
                        REGISTERED_MODEL_NAME,
                        "champion",
                    ).version
                ) == "1"
            ),

            "Registry version count unchanged": (
                len(client.search_model_versions(
                    f"name = '{REGISTERED_MODEL_NAME}'"
                )) == 1
            ),

            "No retraining performed": (
                run.data.tags.get(
                    "retraining_performed"
                ) == "false"
            ),
        }

        assert all(checks.values()), (
            "Portable package upload validation failed."
        )

    tags = {
        "portable_package_uploaded": "true",
        "portable_package_integrity_validated": "true",
        "portable_package_structure_validated": "true",
        "portable_package_artifact_path": ARTIFACT_PATH,
        "portable_package_file_count": str(
            len(expected_checksums)
        ),
        "portable_package_size_bytes": str(local_size),
        "artifact_checksum_algorithm": "SHA-256",
        "packaging_status": "package_uploaded",
    }

    for key, value in tags.items():

        client.set_tag(
            PACKAGING_RUN_ID,
            key,
            value,
        )

    updated_run = client.get_run(
        PACKAGING_RUN_ID
    )

    checks["Upload metadata preserved"] = all(
        updated_run.data.tags.get(key) == value
        for key, value in tags.items()
    )

    checks["Packaging run remains active"] = (
        updated_run.info.status == "RUNNING"
    )

    checks["Temporary download cleaned up"] = (
        not Path(temp_dir).exists()
    )

    print("\n" + "=" * 65)
    print("PORTABLE MODEL UPLOAD VALIDATION")
    print("=" * 65)

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("\nUPLOAD SUMMARY")
    print("Packaging run ID:", PACKAGING_RUN_ID)
    print("Original run ID:", ORIGINAL_RUN_ID)
    print("Application version:", MODEL_VERSION)
    print("Packaging revision:", PACKAGING_REVISION)
    print("Artifact path:", ARTIFACT_PATH)
    print("Package files:", len(expected_checksums))
    print(f"Package size: {local_size / 1024**2:.4f} MiB")
    print("Checksum algorithm: SHA-256")
    print("Champion version: 1")
    print("Registry modified: False")
    print("Retraining performed: False")

    print("\n" + "=" * 65)

    print(
        f"TOTAL: {sum(checks.values())}"
        f"/{len(checks)} PASSED"
    )

    assert all(checks.values()), (
        "Final upload validation failed."
    )

    print("PORTABLE MODEL UPLOAD COMPLETE")

    return checks


if __name__ == "__main__":

    log_portable_model()
