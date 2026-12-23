"""Validate registry model portability and prediction consistency."""

import os
import sys
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.forecasting import EnergyForecaster

from mlops.mlflow_config import (
    configure_mlflow,
    REGISTERED_MODEL_NAME,
    TRACKING_URI,
    REGISTRY_URI,
)

from mlops.log_portable_model import (
    PACKAGING_RUN_ID,
)

from mlops.validate_model_registry import (
    prepare_registry_validation_data,
)


REGISTRY_VERSION = "2"

MODEL_URI = (
    f"models:/{REGISTERED_MODEL_NAME}/{REGISTRY_VERSION}"
)


def validate_registry_portability():

    client = configure_mlflow()

    version = client.get_model_version(
        REGISTERED_MODEL_NAME,
        REGISTRY_VERSION,
    )

    assert version.status == "READY"
    assert version.run_id == PACKAGING_RUN_ID

    assert version.tags.get(
        "artifact_integrity_validated"
    ) == "true"

    champion = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "champion",
    )

    assert str(champion.version) == "1"

    inputs, actual_targets = (
        prepare_registry_validation_data()
    )

    original_model = EnergyForecaster()

    expected = np.asarray(
        original_model.predict(inputs),
        dtype=np.float64,
    )

    with TemporaryDirectory(
        prefix="registry_portability_r2_"
    ) as temp_dir:

        temp_path = Path(temp_dir)

        inputs.to_pickle(
            temp_path / "inputs.pkl"
        )

        np.save(
            temp_path / "expected.npy",
            expected,
        )

        np.save(
            temp_path / "actual_targets.npy",
            np.asarray(actual_targets, dtype=np.float64),
        )

        isolated_code = """
import os
import sys
import importlib.util
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

model_uri = sys.argv[1]

mlflow.set_tracking_uri(sys.argv[2])
mlflow.set_registry_uri(sys.argv[3])

project_root = Path(sys.argv[4]).resolve()

print("=" * 65)
print("ISOLATED REGISTRY PORTABILITY VALIDATION")
print("=" * 65)

print("Working directory:", os.getcwd())
print("Model URI:", model_uri)

checks = {
    "Project mlops package isolated": (
        importlib.util.find_spec("mlops") is None
    ),
    "Project src package isolated": (
        importlib.util.find_spec("src") is None
    ),
}

assert all(checks.values()), (
    "Project source isolation failed."
)

model = mlflow.pyfunc.load_model(model_uri)

checks["Registry model loaded"] = model is not None

import mlops.forecasting_pyfunc
import src.forecasting

wrapper_path = Path(
    mlops.forecasting_pyfunc.__file__
).resolve()

forecasting_path = Path(
    src.forecasting.__file__
).resolve()

checks["Wrapper independent of project source"] = (
    not wrapper_path.is_relative_to(project_root)
)

checks["Forecasting independent of project source"] = (
    not forecasting_path.is_relative_to(project_root)
)

checks["Wrapper loaded from packaged code"] = (
    wrapper_path.parent.name == "mlops"
    and wrapper_path.parent.parent.name == "code"
)

checks["Forecasting loaded from packaged code"] = (
    forecasting_path.parent.name == "src"
    and forecasting_path.parent.parent.name == "code"
)

inputs = pd.read_pickle("inputs.pkl")

expected = np.load("expected.npy")

targets = np.load("actual_targets.npy")

predictions = np.asarray(
    model.predict(inputs),
    dtype=np.float64,
)

single = np.asarray(
    model.predict(inputs.iloc[[0]]),
    dtype=np.float64,
)

reordered = np.asarray(
    model.predict(inputs[inputs.columns[::-1]]),
    dtype=np.float64,
)

original_mae = np.mean(
    np.abs(targets - expected)
)

registry_mae = np.mean(
    np.abs(targets - predictions)
)

original_rmse = np.sqrt(
    np.mean((targets - expected) ** 2)
)

registry_rmse = np.sqrt(
    np.mean((targets - predictions) ** 2)
)

checks.update({
    "Input feature count preserved": (
        inputs.shape[1] == 47
    ),

    "Historical record count preserved": (
        len(inputs) == 2208
    ),

    "Prediction shape preserved": (
        predictions.shape == expected.shape
        == targets.shape
    ),

    "Predictions finite": (
        bool(np.isfinite(predictions).all())
    ),

    "Predictions non-negative": (
        bool((predictions >= 0).all())
    ),

    "Non-zero predictions available": (
        np.count_nonzero(predictions) > 0
    ),

    "Original predictions preserved": (
        bool(np.allclose(
            predictions,
            expected,
            rtol=1e-9,
            atol=1e-9,
        ))
    ),

    "Single prediction consistent": (
        bool(np.allclose(
            single,
            predictions[:1],
            rtol=1e-9,
            atol=1e-9,
        ))
    ),

    "Reordered features consistent": (
        bool(np.allclose(
            reordered,
            predictions,
            rtol=1e-9,
            atol=1e-9,
        ))
    ),

    "Historical MAE preserved": (
        bool(np.isclose(
            original_mae,
            registry_mae,
            rtol=1e-9,
            atol=1e-9,
        ))
    ),

    "Historical RMSE preserved": (
        bool(np.isclose(
            original_rmse,
            registry_rmse,
            rtol=1e-9,
            atol=1e-9,
        ))
    ),
})

print()

for name, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL'} | {name}")

print("\\nREGISTRY PORTABILITY SUMMARY")
print("Wrapper source:", wrapper_path)
print("Forecasting source:", forecasting_path)
print("Historical records:", len(inputs))
print("Input shape:", inputs.shape)
print("Output shape:", predictions.shape)

print(f"Original MAE: {original_mae:.6f} kWh")
print(f"Registry MAE: {registry_mae:.6f} kWh")
print(f"Original RMSE: {original_rmse:.6f} kWh")
print(f"Registry RMSE: {registry_rmse:.6f} kWh")

print(
    "Maximum prediction difference:",
    np.max(np.abs(predictions - expected)),
)

print("\\n" + "=" * 65)

print(
    f"TOTAL: {sum(checks.values())}"
    f"/{len(checks)} PASSED"
)

assert all(checks.values()), (
    "Registry portability validation failed."
)

print("ISOLATED REGISTRY PORTABILITY VALIDATION PASSED")
"""

        env = os.environ.copy()
        env.pop("PYTHONPATH", None)

        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                isolated_code,
                MODEL_URI,
                TRACKING_URI,
                REGISTRY_URI,
                str(Path.cwd().resolve()),
            ],
            cwd=temp_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )

        print(result.stdout)

        if result.stderr:
            print(result.stderr)

        print("Subprocess exit code:", result.returncode)

        if result.returncode != 0:
            raise RuntimeError(
                "Registry portability validation failed."
            )

    champion = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "champion",
    )

    assert str(champion.version) == "1"

    print("Temporary validation files cleaned up.")
    print("Champion version: 1")
    print("Registry metadata modified: False")
    print("Retraining performed: False")


if __name__ == "__main__":

    validate_registry_portability()
