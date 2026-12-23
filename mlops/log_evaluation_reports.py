"""Upload historical model evaluation reports to MLflow."""

from pathlib import Path
from tempfile import TemporaryDirectory

from mlops.mlflow_config import (
    REPORTS_DIR,
    configure_mlflow,
)

from mlops.initialize_run import initialize_run

from mlops.validate_model_artifacts import calculate_sha256


ARTIFACT_PATH = "evaluation_reports"

REQUIRED_REPORTS = (
    "actual_predicted_summary.csv",
    "building_level_mase.csv",
    "building_type_performance.csv",
    "evaluation_metadata.json",
    "extreme_mase_buildings.csv",
    "extreme_residuals.csv",
    "final_model_selection.csv",
    "final_test_metrics.csv",
    "hourly_residual_summary.csv",
    "inference_test_summary.csv",
    "model_improvement_summary.csv",
    "model_performance_summary.csv",
    "residual_summary.csv",
    "robust_mase_summary.csv",
)


def collect_evaluation_reports():
    """Collect report metadata and checksums."""

    inventory = []

    for filename in REQUIRED_REPORTS:

        path = REPORTS_DIR / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size == 0:
            raise ValueError(f"Empty report: {filename}")

        inventory.append({
            "filename": filename,
            "size_bytes": path.stat().st_size,
            "sha256": calculate_sha256(path),
        })

    return inventory


def log_evaluation_reports():
    """Upload reports without overwriting different content."""

    client = configure_mlflow()
    run = initialize_run()

    run_id = run.info.run_id

    inventory = collect_evaluation_reports()

    existing = {
        Path(item.path).name: item
        for item in client.list_artifacts(
            run_id,
            ARTIFACT_PATH,
        )
        if not item.is_dir
    }

    print("\nEVALUATION REPORT UPLOAD")

    for report in inventory:

        filename = report["filename"]

        if filename in existing:

            with TemporaryDirectory() as temp_dir:

                downloaded = Path(
                    client.download_artifacts(
                        run_id,
                        f"{ARTIFACT_PATH}/{filename}",
                        temp_dir,
                    )
                )

                if calculate_sha256(downloaded) != report["sha256"]:
                    raise RuntimeError(
                        f"Existing report checksum mismatch: {filename}"
                    )

            print(f"VERIFIED EXISTING | {filename}")

        else:

            client.log_artifact(
                run_id=run_id,
                local_path=str(REPORTS_DIR / filename),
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

    if set(stored) != {
        item["filename"] for item in inventory
    }:
        raise RuntimeError("Report inventory mismatch.")

    for report in inventory:

        filename = report["filename"]

        if stored[filename].file_size != report["size_bytes"]:
            raise RuntimeError(
                f"Report size mismatch: {filename}"
            )

    client.set_tag(
        run_id,
        "evaluation_reports_uploaded",
        "true",
    )

    client.set_tag(
        run_id,
        "evaluation_report_count",
        str(len(inventory)),
    )

    client.set_tag(
        run_id,
        "evaluation_report_path",
        ARTIFACT_PATH,
    )

    return run_id, inventory


if __name__ == "__main__":

    run_id, inventory = log_evaluation_reports()

    total_bytes = sum(
        item["size_bytes"]
        for item in inventory
    )

    print("\nEVALUATION REPORT UPLOAD SUMMARY")
    print(f"Run ID: {run_id}")
    print(f"Uploaded reports: {len(inventory)}")
    print(f"Total size: {total_bytes / 1024:.2f} KiB")

    print("EVALUATION REPORT UPLOAD COMPLETE")
