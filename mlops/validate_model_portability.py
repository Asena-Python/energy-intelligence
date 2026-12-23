"""Validate model portability outside the project directory."""

import os
import sys
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mlops.package_portable_model import (
    PORTABLE_PACKAGE_DIR,
)

from mlops.prepare_model_signature import (
    prepare_signature_data,
)


def validate_model_portability():

    if not PORTABLE_PACKAGE_DIR.is_dir():
        raise FileNotFoundError(
            PORTABLE_PACKAGE_DIR
        )

    inputs, expected, _ = prepare_signature_data()

    with TemporaryDirectory(
        prefix="energy_portability_r2_"
    ) as temp_dir:

        temp_path = Path(temp_dir)

        inputs.to_pickle(
            temp_path / "inputs.pkl"
        )

        np.save(
            temp_path / "expected_predictions.npy",
            expected,
        )

        isolated_code = """
import os
import sys
import importlib.util
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

package_dir = Path(sys.argv[1]).resolve()

print("=" * 65)
print("ISOLATED MODEL PORTABILITY VALIDATION")
print("=" * 65)

print("Working directory:", os.getcwd())
print("Python executable:", sys.executable)
print("Package directory:", package_dir)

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

model = mlflow.pyfunc.load_model(
    str(package_dir)
)

checks["Portable model loaded"] = (
    model is not None
)

import mlops.forecasting_pyfunc
import src.forecasting

wrapper_path = Path(
    mlops.forecasting_pyfunc.__file__
).resolve()

forecasting_path = Path(
    src.forecasting.__file__
).resolve()

checks["Wrapper loaded from model package"] = (
    wrapper_path.is_relative_to(
        package_dir / "code"
    )
)

checks["Forecasting loaded from model package"] = (
    forecasting_path.is_relative_to(
        package_dir / "code"
    )
)

inputs = pd.read_pickle("inputs.pkl")

expected = np.load(
    "expected_predictions.npy"
)

actual = np.asarray(
    model.predict(inputs),
    dtype=np.float64,
)

single = np.asarray(
    model.predict(inputs.iloc[[0]]),
    dtype=np.float64,
)

reordered = np.asarray(
    model.predict(
        inputs[inputs.columns[::-1]]
    ),
    dtype=np.float64,
)

checks.update({
    "Input feature count preserved": (
        inputs.shape[1] == 47
    ),

    "Input record count preserved": (
        len(inputs) == 24
    ),

    "Prediction shape preserved": (
        actual.shape == expected.shape
    ),

    "Predictions finite": (
        bool(np.isfinite(actual).all())
    ),

    "Predictions non-negative": (
        bool((actual >= 0).all())
    ),

    "Non-zero predictions available": (
        np.count_nonzero(actual) > 0
    ),

    "Original predictions preserved": (
        bool(np.allclose(
            actual,
            expected,
            rtol=1e-9,
            atol=1e-9,
        ))
    ),

    "Single prediction consistent": (
        bool(np.allclose(
            single,
            actual[:1],
            rtol=1e-9,
            atol=1e-9,
        ))
    ),

    "Reordered features consistent": (
        bool(np.allclose(
            reordered,
            actual,
            rtol=1e-9,
            atol=1e-9,
        ))
    ),
})

print()

for name, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL'} | {name}")

print("\\nPORTABILITY SUMMARY")
print("Wrapper source:", wrapper_path)
print("Forecasting source:", forecasting_path)
print("Input shape:", inputs.shape)
print("Output shape:", actual.shape)

print(
    "Maximum prediction difference:",
    np.max(np.abs(actual - expected)),
)

print("\\n" + "=" * 65)

print(
    f"TOTAL: {sum(checks.values())}"
    f"/{len(checks)} PASSED"
)

assert all(checks.values()), (
    "Model portability validation failed."
)

print("ISOLATED MODEL PORTABILITY VALIDATION PASSED")
"""

        env = os.environ.copy()

        env.pop("PYTHONPATH", None)

        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                isolated_code,
                str(PORTABLE_PACKAGE_DIR),
            ],
            cwd=temp_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )

        print(result.stdout)

        if result.stderr:
            print(result.stderr)

        print(
            "Subprocess exit code:",
            result.returncode,
        )

        if result.returncode != 0:
            raise RuntimeError(
                "Isolated model portability validation failed."
            )

    print("Temporary validation files cleaned up.")
    print("Registry modified: False")
    print("Retraining performed: False")


if __name__ == "__main__":

    validate_model_portability()
