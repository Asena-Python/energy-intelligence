"""Prepare representative inputs and MLflow model signature."""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from mlflow.models import infer_signature

from src.forecasting import EnergyForecaster

from mlops.mlflow_config import PROJECT_ROOT


SAMPLE_SITE = "Lamb"
SAMPLE_BUILDING = "Lamb_assembly_Tasha"
SAMPLE_SIZE = 24

CATEGORICAL_FEATURES = [
    "building_id",
    "site_id",
    "primaryspaceusage",
    "sub_primaryspaceusage",
]


def prepare_signature_data():
    """Prepare representative historical model inputs."""

    forecaster = EnergyForecaster()

    feature_order = list(
        forecaster.model.feature_name_
    )

    source = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "engineered_features"
        / f"{SAMPLE_SITE}.parquet"
    )

    columns = list(dict.fromkeys([
        "timestamp",
        *feature_order,
    ]))

    table = pq.read_table(
        source,
        columns=columns,
        filters=[
            ("building_id", "=", SAMPLE_BUILDING),
        ],
    )

    data = table.to_pandas()

    data["timestamp"] = pd.to_datetime(
        data["timestamp"]
    )

    data = data.loc[
        (data["timestamp"] >= "2017-10-01")
        & (data["timestamp"] < "2018-01-01")
    ]

    data = (
        data.sort_values("timestamp")
        .head(SAMPLE_SIZE)
        .reset_index(drop=True)
    )

    if len(data) != SAMPLE_SIZE:
        raise ValueError("Insufficient signature sample records.")

    inputs = data[feature_order].copy()

    numerical_features = [
        column for column in feature_order
        if column not in CATEGORICAL_FEATURES
    ]

    for column in CATEGORICAL_FEATURES:
        inputs[column] = inputs[column].astype(object)

        inputs[column] = inputs[column].where(
            inputs[column].notna(),
            None,
        )

    for column in numerical_features:

        inputs[column] = (
            pd.to_numeric(
                inputs[column],
                errors="raise",
            )
            .replace([np.inf, -np.inf], np.nan)
            .astype("float64")
        )

    predictions = np.asarray(
        forecaster.predict(inputs),
        dtype=np.float64,
    )

    signature = infer_signature(
        inputs,
        predictions,
    )

    return inputs, predictions, signature


if __name__ == "__main__":

    inputs, predictions, signature = (
        prepare_signature_data()
    )

    forecaster = EnergyForecaster()

    input_schema = signature.inputs.inputs

    checks = {
        "Sample records available": len(inputs) == 24,

        "Input feature count correct": (
            inputs.shape[1] == 47
        ),

        "Feature order preserved": (
            list(inputs.columns)
            == list(forecaster.model.feature_name_)
        ),

        "No duplicate input columns": (
            not inputs.columns.duplicated().any()
        ),

        "Categorical feature count correct": (
            len(CATEGORICAL_FEATURES) == 4
        ),

        "Numerical feature count correct": (
            len(inputs.columns)
            - len(CATEGORICAL_FEATURES) == 43
        ),

        "Numerical inputs are float64": all(
            inputs[column].dtype == np.dtype("float64")
            for column in inputs.columns
            if column not in CATEGORICAL_FEATURES
        ),

        "Categorical inputs contain strings or nulls": all(
            inputs[column].dropna().map(
                lambda value: isinstance(value, str)
            ).all()
            for column in CATEGORICAL_FEATURES
        ),

        "Prediction count matches input": (
            len(predictions) == len(inputs)
        ),

        "Predictions finite": (
            np.isfinite(predictions).all()
        ),

        "Predictions non-negative": (
            (predictions >= 0).all()
        ),

        "Signature input count correct": (
            len(input_schema) == 47
        ),

        "Signature input order correct": (
            [item.name for item in input_schema]
            == list(inputs.columns)
        ),

        "Signature output available": (
            signature.outputs is not None
        ),
    }

    print("=" * 65)
    print("MODEL SIGNATURE PREPARATION VALIDATION")
    print("=" * 65)

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("\nSIGNATURE SUMMARY")
    print(f"Sample site: {SAMPLE_SITE}")
    print(f"Sample building: {SAMPLE_BUILDING}")
    print(f"Input shape: {inputs.shape}")
    print(f"Prediction shape: {predictions.shape}")

    print("\nMODEL SIGNATURE")
    print(signature)

    print("\nSAMPLE PREDICTIONS")
    print(predictions[:5])

    print("\n" + "=" * 65)
    print(f"TOTAL: {sum(checks.values())}/{len(checks)} PASSED")

    assert all(checks.values()), (
        "Model signature preparation failed."
    )

    print("MODEL SIGNATURE PREPARATION COMPLETE")
