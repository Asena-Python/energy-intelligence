"""Package the existing forecasting model in MLflow format."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import mlflow.pyfunc
import numpy as np

from mlflow.models import Model

from mlops.mlflow_config import (
    PROJECT_ROOT,
    MODEL_DIR,
    MODEL_NAME,
    MODEL_VERSION,
    configure_mlflow,
)

from mlops.forecasting_pyfunc import (
    EnergyForecastingPyFunc,
)

from mlops.prepare_model_signature import (
    prepare_signature_data,
)

from mlops.validate_model_artifacts import (
    calculate_sha256,
    REQUIRED_ARTIFACTS,
)


PACKAGE_DIR = (
    PROJECT_ROOT
    / "mlflow_storage"
    / "packages"
    / f"{MODEL_NAME}_v{MODEL_VERSION}"
)


def collect_requirements():
    """Preserve the verified inference dependencies."""

    requirements = [
        line.strip()
        for line in (
            MODEL_DIR / "requirements_inference.txt"
        ).read_text().splitlines()
        if line.strip()
        and not line.strip().startswith("#")
    ]

    requirements = [
        line for line in requirements
        if not line.lower().startswith("mlflow")
    ]

    requirements.append(
        f"mlflow=={mlflow.__version__}"
    )

    return requirements


def validate_package(package_dir):
    """Validate the packaged model and prediction consistency."""

    inputs, expected, signature = (
        prepare_signature_data()
    )

    metadata = Model.load(
        str(package_dir / "MLmodel")
    )

    loaded_model = mlflow.pyfunc.load_model(
        str(package_dir)
    )

    predictions = np.asarray(
        loaded_model.predict(inputs),
        dtype=np.float64,
    )

    checks = {
        "MLmodel metadata exists": (
            package_dir / "MLmodel"
        ).is_file(),

        "Requirements file exists": (
            package_dir / "requirements.txt"
        ).is_file(),

        "Conda environment exists": (
            package_dir / "conda.yaml"
        ).is_file(),

        "Python environment exists": (
            package_dir / "python_env.yaml"
        ).is_file(),

        "PyFunc flavor available": (
            "python_function" in metadata.flavors
        ),

        "Model signature available": (
            metadata.signature is not None
        ),

        "Input signature matches": (
            metadata.signature.inputs.to_dict()
            == signature.inputs.to_dict()
        ),

        "Output signature matches": (
            metadata.signature.outputs.to_dict()
            == signature.outputs.to_dict()
        ),

        "Input example available": (
            metadata.saved_input_example_info is not None
        ),

        "Packaged model loaded": (
            loaded_model is not None
        ),

        "Prediction shape preserved": (
            predictions.shape == expected.shape
        ),

        "Predictions finite": (
            np.isfinite(predictions).all()
        ),

        "Predictions non-negative": (
            (predictions >= 0).all()
        ),

        "Packaged predictions match original": (
            np.allclose(
                predictions,
                expected,
                rtol=1e-9,
                atol=1e-9,
            )
        ),

        "Non-zero predictions verified": (
            np.count_nonzero(predictions) > 0
        ),
    }

    artifact_config = metadata.flavors[
        "python_function"
    ]["artifacts"]["forecasting_model"]

    packaged_artifact_dir = (
        package_dir / artifact_config["path"]
    )

    for filename in REQUIRED_ARTIFACTS:

        packaged_file = (
            packaged_artifact_dir / filename
        )

        original_file = MODEL_DIR / filename

        checks[f"Packaged checksum: {filename}"] = (
            packaged_file.is_file()
            and calculate_sha256(packaged_file)
            == calculate_sha256(original_file)
        )

    print("\n" + "=" * 65)
    print("MLFLOW MODEL PACKAGE VALIDATION")
    print("=" * 65)

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("\nPACKAGE SUMMARY")
    print(f"Package path: {package_dir}")
    print(f"Input shape: {inputs.shape}")
    print(f"Output shape: {predictions.shape}")

    print(
        "Maximum prediction difference: "
        f"{np.max(np.abs(predictions - expected)):.12f}"
    )

    print(
        f"TOTAL: {sum(checks.values())}"
        f"/{len(checks)} PASSED"
    )

    assert all(checks.values()), (
        "Model package validation failed."
    )

    return checks


def package_forecasting_model():
    """Create a reusable local MLflow model package."""

    configure_mlflow()

    if PACKAGE_DIR.exists():

        print("Existing model package detected.")

        validate_package(PACKAGE_DIR)

        return PACKAGE_DIR

    PACKAGE_DIR.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    inputs, predictions, signature = (
        prepare_signature_data()
    )

    requirements = collect_requirements()

    print("Creating MLflow model package...")

    with TemporaryDirectory(
        dir=PACKAGE_DIR.parent
    ) as temp_dir:

        temporary_package = (
            Path(temp_dir) / "model"
        )

        mlflow.pyfunc.save_model(
            path=str(temporary_package),

            python_model=EnergyForecastingPyFunc(),

            artifacts={
                "forecasting_model": str(MODEL_DIR),
            },

            code_paths=[
                str(PROJECT_ROOT / "src"),
                str(
                    PROJECT_ROOT
                    / "mlops"
                    / "forecasting_pyfunc.py"
                ),
            ],

            signature=signature,

            input_example=inputs.head(5),

            pip_requirements=requirements,

            metadata={
                "project": "Energy Intelligence",
                "model_name": MODEL_NAME,
                "application_model_version": MODEL_VERSION,
                "forecast_horizon_hours": 1,
                "target": "electricity_kwh",
                "retraining_performed": False,
            },
        )

        validate_package(temporary_package)

        temporary_package.rename(PACKAGE_DIR)

    return PACKAGE_DIR


if __name__ == "__main__":

    package_dir = package_forecasting_model()

    total_bytes = sum(
        path.stat().st_size
        for path in package_dir.rglob("*")
        if path.is_file()
    )

    print("\nFINAL PACKAGE INFORMATION")
    print(f"Model: {MODEL_NAME}")
    print(f"Application version: {MODEL_VERSION}")
    print(f"Package directory: {package_dir}")
    print(f"Package size: {total_bytes / 1024**2:.4f} MiB")

    print("\nMLFLOW MODEL PACKAGING COMPLETE")
