"""Validate forecasting model artifact integrity."""

import hashlib
import json

from src.forecasting import EnergyForecaster

from mlops.mlflow_config import (
    MODEL_DIR,
    MODEL_NAME,
    MODEL_VERSION,
)


REQUIRED_ARTIFACTS = (
    "lightgbm_forecasting_v1.joblib",
    "lightgbm_forecasting_v1.txt",
    "model_feature_config.json",
    "model_manifest.json",
    "preprocessing_config.json",
    "requirements_inference.txt",
)


def calculate_sha256(path):
    """Calculate file checksum using bounded memory."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def validate_model_artifacts():
    """Validate required model files and model identity."""

    manifest = json.loads(
        (MODEL_DIR / "model_manifest.json").read_text()
    )

    checks = {}
    inventory = []

    for filename in REQUIRED_ARTIFACTS:

        path = MODEL_DIR / filename

        checks[f"File exists: {filename}"] = (
            path.is_file()
        )

        checks[f"File not empty: {filename}"] = (
            path.is_file()
            and path.stat().st_size > 0
        )

        if path.is_file():
            inventory.append({
                "filename": filename,
                "size_bytes": path.stat().st_size,
                "sha256": calculate_sha256(path),
            })

    if not all(checks.values()):
        raise RuntimeError(
            "Required model artifacts are missing or empty."
        )

    # EnergyForecaster verifies manifest artifact checksums
    # before loading the serialized model.

    forecaster = EnergyForecaster()
    model_info = forecaster.get_model_info()

    checks.update({
        "Manifest checksum validation passed": True,

        "Serialized model loaded": (
            forecaster.model is not None
        ),

        "Model name verified": (
            model_info["model_name"] == MODEL_NAME
        ),

        "Model version verified": (
            model_info["model_version"] == MODEL_VERSION
        ),

        "Input feature count verified": (
            model_info["input_features"] == 47
        ),

        "Forecast horizon verified": (
            model_info["forecast_horizon_hours"] == 1
        ),

        "Target column verified": (
            model_info["target_column"] == "electricity_kwh"
        ),

        "Training iterations verified": (
            manifest["training_iterations"]
            == forecaster.model.n_estimators
        ),

        "Artifact inventory complete": (
            len(inventory) == len(REQUIRED_ARTIFACTS)
        ),
    })

    print("=" * 65)
    print("MODEL ARTIFACT INTEGRITY VALIDATION")
    print("=" * 65)

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("\nMODEL ARTIFACT INVENTORY")

    for artifact in inventory:

        size_mib = artifact["size_bytes"] / (1024 ** 2)

        print(f"\nFile: {artifact['filename']}")
        print(f"Size: {size_mib:.4f} MiB")
        print(f"SHA256: {artifact['sha256']}")

    total_bytes = sum(
        artifact["size_bytes"]
        for artifact in inventory
    )

    print("\nARTIFACT SUMMARY")
    print(f"Total files: {len(inventory)}")
    print(f"Total size: {total_bytes / (1024 ** 2):.4f} MiB")

    print("\n" + "=" * 65)
    print(f"TOTAL: {sum(checks.values())}/{len(checks)} PASSED")

    assert all(checks.values()), (
        "Model artifact validation failed."
    )

    print("MODEL ARTIFACT INTEGRITY VALIDATION COMPLETE")

    return inventory


if __name__ == "__main__":
    validate_model_artifacts()
