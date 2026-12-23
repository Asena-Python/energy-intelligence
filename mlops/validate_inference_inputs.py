"""Validate registry inference input schema and edge cases."""

import numpy as np
import pandas as pd

from mlflow.exceptions import MlflowException

from src.forecasting import EnergyForecaster

from mlops.registry_inference import RegistryForecaster

from mlops.mlflow_config import (
    PROJECT_ROOT,
    configure_mlflow,
    REGISTERED_MODEL_NAME,
)

from mlops.validate_model_registry import (
    prepare_registry_validation_data,
)


def validate_inference_inputs():
    """Validate valid, malformed and incomplete model inputs."""

    client = configure_mlflow()

    expected_registry_version = str(
        client.get_model_version_by_alias(
            REGISTERED_MODEL_NAME,
            "champion",
        ).version
    )

    registry = RegistryForecaster()

    assert str(registry.registry_version) == (
        expected_registry_version
    )
    original = EnergyForecaster()

    inputs, _ = prepare_registry_validation_data()

    sample = inputs.iloc[:48].copy()

    expected = original.predict(sample)

    numerical = registry.numerical_features[0]
    categorical = registry.categorical_features[0]

    checks = {}

    def matches(first, second):

        return (
            first.shape == second.shape
            and np.allclose(
                first,
                second,
                rtol=1e-9,
                atol=1e-9,
            )
        )

    def rejects(data):

        try:
            registry.predict(data)

        except (ValueError, TypeError, MlflowException):
            return True

        return False

    # 1. Standard inference inputs

    predictions = registry.predict(sample)

    checks["Standard batch accepted"] = (
        matches(predictions, expected)
    )

    checks["Single record accepted"] = (
        matches(
            registry.predict(sample.iloc[[0]]),
            expected[:1],
        )
    )

    checks["Reordered features accepted"] = (
        matches(
            registry.predict(
                sample[sample.columns[::-1]]
            ),
            expected,
        )
    )

    extra_columns = sample.copy()
    extra_columns["unused_feature"] = 999

    checks["Additional columns safely ignored"] = (
        matches(
            registry.predict(extra_columns),
            expected,
        )
    )

    float32_input = sample.copy()

    for column in registry.numerical_features:
        float32_input[column] = (
            float32_input[column].astype("float32")
        )

    checks["Float32 numerical inputs accepted"] = (
        matches(
            registry.predict(float32_input),
            original.predict(float32_input),
        )
    )

    numeric_strings = sample.copy()

    numeric_strings[numerical] = (
        numeric_strings[numerical].astype(str)
    )

    checks["Numeric strings converted correctly"] = (
        matches(
            registry.predict(numeric_strings),
            original.predict(numeric_strings),
        )
    )

    # 2. Missing and non-finite feature values

    missing_numeric = sample.copy()

    missing_numeric.loc[
        missing_numeric.index[0],
        numerical,
    ] = np.nan

    checks["Missing numerical value handled"] = (
        matches(
            registry.predict(missing_numeric),
            original.predict(missing_numeric),
        )
    )

    positive_infinity = sample.copy()

    positive_infinity.loc[
        positive_infinity.index[0],
        numerical,
    ] = np.inf

    checks["Positive infinity handled"] = (
        matches(
            registry.predict(positive_infinity),
            original.predict(positive_infinity),
        )
    )

    negative_infinity = sample.copy()

    negative_infinity.loc[
        negative_infinity.index[0],
        numerical,
    ] = -np.inf

    checks["Negative infinity handled"] = (
        matches(
            registry.predict(negative_infinity),
            original.predict(negative_infinity),
        )
    )

    missing_category = sample.copy()

    missing_category.loc[
        missing_category.index[0],
        categorical,
    ] = None

    checks["Missing categorical value handled"] = (
        matches(
            registry.predict(missing_category),
            original.predict(missing_category),
        )
    )

    unknown_category = sample.copy()

    unknown_category.loc[
        unknown_category.index[0],
        categorical,
    ] = "__UNKNOWN_CATEGORY__"

    checks["Unknown category behavior preserved"] = (
        matches(
            registry.predict(unknown_category),
            original.predict(unknown_category),
        )
    )

    # 3. Invalid input rejection

    checks["Empty DataFrame rejected"] = (
        rejects(sample.iloc[:0])
    )

    checks["Missing numerical feature rejected"] = (
        rejects(sample.drop(columns=[numerical]))
    )

    checks["Missing categorical feature rejected"] = (
        rejects(sample.drop(columns=[categorical]))
    )

    duplicate_columns = pd.concat(
        [sample, sample[[numerical]]],
        axis=1,
    )

    checks["Duplicate columns rejected"] = (
        rejects(duplicate_columns)
    )

    invalid_numeric = sample.copy()

    invalid_numeric[numerical] = (
        invalid_numeric[numerical].astype(object)
    )

    invalid_numeric.loc[
        invalid_numeric.index[0],
        numerical,
    ] = "invalid_numeric_value"

    checks["Invalid numerical string rejected"] = (
        rejects(invalid_numeric)
    )

    checks["None input rejected"] = rejects(None)

    checks["List input rejected"] = (
        rejects(sample.to_dict("records"))
    )

    checks["Dictionary input rejected"] = (
        rejects(sample.to_dict())
    )

    checks["NumPy array input rejected"] = (
        rejects(sample.to_numpy())
    )

    # 4. Output and service stability

    checks["Output dimensions correct"] = (
        predictions.shape == (len(sample),)
    )

    checks["Output dtype correct"] = (
        predictions.dtype == np.float64
    )

    checks["Output values finite"] = (
        np.isfinite(predictions).all()
    )

    checks["Output values non-negative"] = (
        (predictions >= 0).all()
    )

    repeated = registry.predict(sample)

    checks["Service stable after invalid requests"] = (
        matches(repeated, predictions)
    )

    checks["Model version remains unchanged"] = (
        str(registry.get_model_info()["registry_version"])
        == expected_registry_version
        and str(
            client.get_model_version_by_alias(
                REGISTERED_MODEL_NAME,
                "champion",
            ).version
        ) == expected_registry_version
    )

    print("\n" + "=" * 65)
    print("REGISTRY INPUT SCHEMA AND EDGE CASE VALIDATION")
    print("=" * 65)

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("\nVALIDATION SUMMARY")
    print("Registry version:", expected_registry_version)
    print(f"Sample records: {len(sample)}")
    print(f"Required features: {len(registry.feature_order)}")
    print(f"Numerical features: {len(registry.numerical_features)}")
    print(f"Categorical features: {len(registry.categorical_features)}")

    print(
        "Maximum prediction difference: "
        f"{np.max(np.abs(predictions - expected)):.12f}"
    )

    print("\n" + "=" * 65)
    print(f"TOTAL: {sum(checks.values())}/{len(checks)} PASSED")

    assert all(checks.values()), (
        "Inference input validation failed."
    )

    print("REGISTRY INPUT SCHEMA VALIDATION COMPLETE")

    return checks


if __name__ == "__main__":
    validate_inference_inputs()
