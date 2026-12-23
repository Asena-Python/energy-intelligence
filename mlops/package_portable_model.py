"""Create a portable MLflow forecasting model package."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import mlflow.pyfunc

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

from mlops.package_forecasting_model import (
    collect_requirements,
    validate_package,
)


PACKAGING_REVISION = 2

PORTABLE_PACKAGE_DIR = (
    PROJECT_ROOT
    / "mlflow_storage"
    / "packages"
    / f"{MODEL_NAME}_v{MODEL_VERSION}_r{PACKAGING_REVISION}"
)


def validate_portable_structure(package_dir):
    """Verify the required Python package structure."""

    required_files = [
        "code/mlops/__init__.py",
        "code/mlops/forecasting_pyfunc.py",
        "code/src/__init__.py",
        "code/src/forecasting.py",
    ]

    checks = {
        f"Required package file: {filename}": (
            package_dir / filename
        ).is_file()
        for filename in required_files
    }

    checks["Incorrect flattened wrapper absent"] = (
        not (
            package_dir
            / "code"
            / "forecasting_pyfunc.py"
        ).exists()
    )

    print("\nPORTABLE PACKAGE STRUCTURE")

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    assert all(checks.values()), (
        "Portable package structure validation failed."
    )

    print(
        f"TOTAL: {sum(checks.values())}"
        f"/{len(checks)} PASSED"
    )

    return checks


def package_portable_model():
    """Package the original model with preserved import paths."""

    configure_mlflow()

    if PORTABLE_PACKAGE_DIR.exists():

        print("Existing portable package detected.")

        validate_portable_structure(PORTABLE_PACKAGE_DIR)
        validate_package(PORTABLE_PACKAGE_DIR)

        return PORTABLE_PACKAGE_DIR

    PORTABLE_PACKAGE_DIR.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    inputs, expected, signature = prepare_signature_data()

    requirements = collect_requirements()

    with TemporaryDirectory(
        dir=PORTABLE_PACKAGE_DIR.parent
    ) as temp_dir:

        temp_path = Path(temp_dir)

        staged_mlops = temp_path / "mlops"
        staged_src = temp_path / "src"

        staged_mlops.mkdir()
        staged_src.mkdir()

        for filename in (
            "__init__.py",
            "forecasting_pyfunc.py",
        ):
            shutil.copy2(
                PROJECT_ROOT / "mlops" / filename,
                staged_mlops / filename,
            )

        for filename in (
            "__init__.py",
            "forecasting.py",
        ):
            shutil.copy2(
                PROJECT_ROOT / "src" / filename,
                staged_src / filename,
            )

        temporary_package = temp_path / "model"

        mlflow.pyfunc.save_model(
            path=str(temporary_package),

            python_model=EnergyForecastingPyFunc(),

            artifacts={
                "forecasting_model": str(MODEL_DIR),
            },

            code_paths=[
                str(staged_src),
                str(staged_mlops),
            ],

            signature=signature,

            input_example=inputs.head(5),

            pip_requirements=requirements,

            metadata={
                "project": "Energy Intelligence",
                "model_name": MODEL_NAME,
                "application_model_version": MODEL_VERSION,
                "packaging_revision": PACKAGING_REVISION,
                "forecast_horizon_hours": 1,
                "target": "electricity_kwh",
                "retraining_performed": False,
            },
        )

        validate_portable_structure(temporary_package)

        validate_package(temporary_package)

        temporary_package.rename(PORTABLE_PACKAGE_DIR)

    return PORTABLE_PACKAGE_DIR


if __name__ == "__main__":

    package_dir = package_portable_model()

    total_bytes = sum(
        path.stat().st_size
        for path in package_dir.rglob("*")
        if path.is_file()
    )

    print("\n" + "=" * 65)
    print("PORTABLE MODEL PACKAGE SUMMARY")
    print("=" * 65)

    print(f"Model: {MODEL_NAME}")
    print(f"Application version: {MODEL_VERSION}")
    print(f"Packaging revision: {PACKAGING_REVISION}")
    print(f"Package directory: {package_dir}")
    print(f"Package size: {total_bytes / 1024**2:.4f} MiB")
    print("Retraining performed: False")
    print("Registry modified: False")

    print("\nPORTABLE MODEL PACKAGING COMPLETE")
