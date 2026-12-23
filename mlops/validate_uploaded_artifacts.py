"""Validate downloaded MLflow artifacts and model integrity."""

from pathlib import Path
from tempfile import TemporaryDirectory

from src.forecasting import EnergyForecaster

from mlops.mlflow_config import (
    MODEL_NAME,
    MODEL_VERSION,
    configure_mlflow,
)

from mlops.initialize_run import initialize_run

from mlops.validate_model_artifacts import (
    validate_model_artifacts,
    calculate_sha256,
)

from mlops.log_evaluation_reports import (
    collect_evaluation_reports,
)


def validate_uploaded_artifacts():
    """Download and verify all tracked model files and reports."""

    client = configure_mlflow()
    run = initialize_run()

    run_id = run.info.run_id

    model_inventory = validate_model_artifacts()
    report_inventory = collect_evaluation_reports()

    checks = {}

    with TemporaryDirectory() as temp_dir:

        download_root = Path(temp_dir)

        model_destination = download_root / "model"
        report_destination = download_root / "reports"

        model_destination.mkdir()
        report_destination.mkdir()

        model_dir = Path(
            client.download_artifacts(
                run_id,
                "forecasting_model",
                str(model_destination),
            )
        )

        report_dir = Path(
            client.download_artifacts(
                run_id,
                "evaluation_reports",
                str(report_destination),
            )
        )

        checks["Model directory downloaded"] = (
            model_dir.is_dir()
        )

        checks["Report directory downloaded"] = (
            report_dir.is_dir()
        )

        groups = [
            ("Model", model_dir, model_inventory),
            ("Report", report_dir, report_inventory),
        ]

        for group, directory, inventory in groups:

            expected_names = {
                item["filename"]
                for item in inventory
            }

            actual_names = {
                path.name
                for path in directory.iterdir()
                if path.is_file()
            }

            checks[f"{group} inventory matches"] = (
                actual_names == expected_names
            )

            for artifact in inventory:

                filename = artifact["filename"]
                path = directory / filename

                checks[f"{group} size: {filename}"] = (
                    path.is_file()
                    and path.stat().st_size
                    == artifact["size_bytes"]
                )

                checks[f"{group} SHA256: {filename}"] = (
                    path.is_file()
                    and calculate_sha256(path)
                    == artifact["sha256"]
                )

        if not all(checks.values()):
            raise RuntimeError(
                "Downloaded artifact integrity check failed."
            )

        # Load the model directly from downloaded artifacts.

        downloaded_model = EnergyForecaster(
            model_dir=model_dir
        )

        original_model = EnergyForecaster()

        downloaded_info = downloaded_model.get_model_info()
        original_info = original_model.get_model_info()

        checks.update({

            "Downloaded model loaded": (
                downloaded_model.model is not None
            ),

            "Model name preserved": (
                downloaded_info["model_name"] == MODEL_NAME
            ),

            "Model version preserved": (
                downloaded_info["model_version"] == MODEL_VERSION
            ),

            "Model metadata identical": (
                downloaded_info == original_info
            ),

            "Feature order identical": (
                downloaded_model.model.feature_name_
                == original_model.model.feature_name_
            ),

            "Model parameters identical": (
                downloaded_model.model.get_params()
                == original_model.model.get_params()
            ),

            "Input feature count preserved": (
                downloaded_info["input_features"] == 47
            ),

            "Forecast horizon preserved": (
                downloaded_info["forecast_horizon_hours"] == 1
            ),

            "Target column preserved": (
                downloaded_info["target_column"]
                == "electricity_kwh"
            ),

            "All twenty files verified": (
                len(model_inventory)
                + len(report_inventory) == 20
            ),
        })

    checks["Temporary download directory cleaned"] = (
        not download_root.exists()
    )

    print("\n" + "=" * 65)
    print("MLFLOW ARTIFACT DOWNLOAD AND INTEGRITY VALIDATION")
    print("=" * 65)

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("\nARTIFACT VALIDATION SUMMARY")
    print(f"Run ID: {run_id}")
    print(f"Model artifacts: {len(model_inventory)}")
    print(f"Evaluation reports: {len(report_inventory)}")
    print("Total downloaded files: 20")
    print("Checksum algorithm: SHA-256")

    print("\n" + "=" * 65)
    print(f"TOTAL: {sum(checks.values())}/{len(checks)} PASSED")

    assert all(checks.values()), (
        "Uploaded artifact validation failed."
    )

    client.set_tag(
        run_id,
        "artifact_integrity_validated",
        "true",
    )

    client.set_tag(
        run_id,
        "artifact_checksum_algorithm",
        "SHA-256",
    )

    print("MLFLOW ARTIFACT INTEGRITY VALIDATION COMPLETE")

    return checks


if __name__ == "__main__":
    validate_uploaded_artifacts()
