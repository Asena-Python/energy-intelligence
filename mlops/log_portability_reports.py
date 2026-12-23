"""Upload and verify packaging migration validation reports."""

import hashlib

from pathlib import Path
from tempfile import TemporaryDirectory

from mlops.mlflow_config import (
    configure_mlflow,
    REGISTERED_MODEL_NAME,
    PROJECT_ROOT,
)

from mlops.initialize_packaging_run import ORIGINAL_RUN_ID
from mlops.log_portable_model import PACKAGING_RUN_ID


ARTIFACT_PATH = "mlops_validation"

REPORT_NAMES = (
    "model_portability_report.md",
    "multi_building_inference_validation_v2.csv",
    "inference_performance_validation_v2.csv",
    "model_loading_performance_v2.csv",
)


def calculate_sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def log_portability_reports():

    client = configure_mlflow()

    report_dir = PROJECT_ROOT / "reports" / "mlops"

    original_run = client.get_run(ORIGINAL_RUN_ID)
    packaging_run = client.get_run(PACKAGING_RUN_ID)

    champion = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "champion",
    )

    assert original_run.info.status == "FINISHED"
    assert packaging_run.info.status == "RUNNING"
    assert str(champion.version) == "2"
    assert champion.run_id == PACKAGING_RUN_ID

    assert packaging_run.data.tags.get(
        "packaging_revision"
    ) == "2"

    assert packaging_run.data.tags.get(
        "source_run_id"
    ) == ORIGINAL_RUN_ID

    assert packaging_run.data.tags.get(
        "champion_inference_validated"
    ) == "true"

    original_snapshot = (
        dict(original_run.data.params),
        dict(original_run.data.metrics),
        dict(original_run.data.tags),
    )

    local_reports = {
        name: report_dir / name
        for name in REPORT_NAMES
    }

    assert all(
        path.is_file()
        for path in local_reports.values()
    )

    local_checksums = {
        name: calculate_sha256(path)
        for name, path in local_reports.items()
    }

    local_sizes = {
        name: path.stat().st_size
        for name, path in local_reports.items()
    }

    report_content = local_reports[
        "model_portability_report.md"
    ].read_text()

    assert all(
        local_checksums[name] in report_content
        for name in REPORT_NAMES
        if name != "model_portability_report.md"
    ), "Report evidence checksum mismatch."

    existing_artifacts = {
        Path(artifact.path).name: artifact
        for artifact in client.list_artifacts(
            PACKAGING_RUN_ID,
            ARTIFACT_PATH,
        )
    }

    assert set(existing_artifacts).issubset(
        REPORT_NAMES
    ), "Unexpected artifacts in validation directory."

    # Verify existing artifacts before uploading anything.

    with TemporaryDirectory() as temp_dir:

        for name in existing_artifacts:

            downloaded = Path(
                client.download_artifacts(
                    PACKAGING_RUN_ID,
                    f"{ARTIFACT_PATH}/{name}",
                    dst_path=temp_dir,
                )
            )

            assert calculate_sha256(downloaded) == (
                local_checksums[name]
            ), f"Existing artifact differs: {name}"

    print("=" * 70)
    print("PORTABILITY VALIDATION REPORT UPLOAD")
    print("=" * 70)

    for name, path in local_reports.items():

        if name in existing_artifacts:

            print(f"Already verified: {name}")

        else:

            client.log_artifact(
                PACKAGING_RUN_ID,
                str(path),
                artifact_path=ARTIFACT_PATH,
            )

            print(f"Uploaded: {name}")

    uploaded_artifacts = client.list_artifacts(
        PACKAGING_RUN_ID,
        ARTIFACT_PATH,
    )

    uploaded_names = {
        Path(artifact.path).name
        for artifact in uploaded_artifacts
    }

    checks = {
        "Original run finished": (
            original_run.info.status == "FINISHED"
        ),

        "Packaging run active": (
            packaging_run.info.status == "RUNNING"
        ),

        "Champion version correct": (
            str(champion.version) == "2"
        ),

        "Champion linked to packaging run": (
            champion.run_id == PACKAGING_RUN_ID
        ),

        "Local reports available": (
            len(local_reports) == 4
        ),

        "Uploaded report count correct": (
            len(uploaded_artifacts) == 4
        ),

        "Uploaded filenames correct": (
            uploaded_names == set(REPORT_NAMES)
        ),
    }

    with TemporaryDirectory() as temp_dir:

        for name in REPORT_NAMES:

            downloaded = Path(
                client.download_artifacts(
                    PACKAGING_RUN_ID,
                    f"{ARTIFACT_PATH}/{name}",
                    dst_path=temp_dir,
                )
            )

            checks[f"{name}: downloaded"] = (
                downloaded.is_file()
            )

            checks[f"{name}: size verified"] = (
                downloaded.stat().st_size
                == local_sizes[name]
            )

            checks[f"{name}: SHA-256 verified"] = (
                calculate_sha256(downloaded)
                == local_checksums[name]
            )

    assert all(checks.values()), (
        "Report artifact validation failed."
    )

    current_original = client.get_run(
        ORIGINAL_RUN_ID
    )

    current_packaging = client.get_run(
        PACKAGING_RUN_ID
    )

    current_champion = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "champion",
    )

    checks.update({
        "Original run metadata unchanged": (
            (
                dict(current_original.data.params),
                dict(current_original.data.metrics),
                dict(current_original.data.tags),
            ) == original_snapshot
        ),

        "Original parameters preserved": (
            len(current_original.data.params) == 42
        ),

        "Original metrics preserved": (
            len(current_original.data.metrics) == 25
        ),

        "Packaging run has no training parameters": (
            len(current_packaging.data.params) == 0
        ),

        "Packaging run has no training metrics": (
            len(current_packaging.data.metrics) == 0
        ),

        "Champion alias unchanged": (
            str(current_champion.version) == "2"
        ),

        "Local report checksums unchanged": (
            all(
                calculate_sha256(path)
                == local_checksums[name]
                for name, path in local_reports.items()
            )
        ),

        "No retraining recorded": (
            current_packaging.data.tags.get(
                "retraining_performed"
            ) == "false"
        ),

        "No production deployment recorded": (
            current_packaging.data.tags.get(
                "production_deployed"
            ) == "false"
        ),
    })

    assert all(checks.values())

    tags = {
        "portability_reports_uploaded": "true",
        "portability_report_count": "4",
        "portability_report_path": ARTIFACT_PATH,
        "portability_report_integrity_validated": "true",
        "portability_documentation_validated": "true",
        "packaging_status": "reports_uploaded",
    }

    for key, value in tags.items():

        client.set_tag(
            PACKAGING_RUN_ID,
            key,
            value,
        )

    final_run = client.get_run(
        PACKAGING_RUN_ID
    )

    checks["Report metadata recorded"] = all(
        final_run.data.tags.get(key) == value
        for key, value in tags.items()
    )

    checks["Packaging run remains active"] = (
        final_run.info.status == "RUNNING"
    )

    print("\n" + "=" * 70)
    print("REPORT UPLOAD VALIDATION")
    print("=" * 70)

    for name, passed in checks.items():

        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("\nUPLOAD SUMMARY")
    print("Packaging run:", PACKAGING_RUN_ID)
    print("Artifact directory:", ARTIFACT_PATH)
    print("Reports uploaded:", len(uploaded_artifacts))
    print("SHA-256 verification: 4/4")
    print("Total report bytes:", sum(local_sizes.values()))
    print("Champion version:", current_champion.version)
    print("Original run status:", current_original.info.status)
    print("Packaging run status:", final_run.info.status)
    print("Retraining performed: False")

    print("\n" + "=" * 70)

    print(
        f"TOTAL: {sum(checks.values())}"
        f"/{len(checks)} PASSED"
    )

    assert all(checks.values())

    print("PORTABILITY REPORT UPLOAD COMPLETE")

    return checks


if __name__ == "__main__":

    log_portability_reports()
