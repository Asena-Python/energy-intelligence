"""Validate registered forecasting model and prediction consistency."""

import mlflow
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.forecasting import EnergyForecaster

from mlops.mlflow_config import (
    PROJECT_ROOT,
    MODEL_NAME,
    MODEL_VERSION,
    REGISTERED_MODEL_NAME,
    configure_mlflow,
)

from mlops.initialize_run import initialize_run

from mlops.configure_model_alias import MODEL_ALIAS

from mlops.prepare_model_signature import (
    CATEGORICAL_FEATURES,
)


def prepare_registry_validation_data():
    """Prepare valid historical test observations."""

    forecaster = EnergyForecaster()

    feature_order = list(
        forecaster.model.feature_name_
    )

    source = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "engineered_features"
        / "Lamb.parquet"
    )

    columns = list(dict.fromkeys([
        "timestamp",
        "electricity_kwh",
        "electricity_imputed_flag",
        *feature_order,
    ]))

    table = pq.read_table(
        source,
        columns=columns,
        filters=[
            ("building_id", "=", "Lamb_assembly_Tasha"),
        ],
    )

    data = table.to_pandas()

    data["timestamp"] = pd.to_datetime(
        data["timestamp"]
    )

    target = pd.to_numeric(
        data["electricity_kwh"],
        errors="raise",
    )

    valid = (
        (data["timestamp"] >= "2017-10-01")
        & (data["timestamp"] < "2018-01-01")
        & target.notna()
        & np.isfinite(target)
        & (target >= 0)
        & data["electricity_imputed_flag"].eq(False)
    )

    data = (
        data.loc[valid]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    if data.empty:
        raise ValueError("No valid historical test records.")

    if data["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps detected.")

    inputs = data[feature_order].copy()

    for column in feature_order:

        if column in CATEGORICAL_FEATURES:

            inputs[column] = inputs[column].astype(object)

            inputs[column] = inputs[column].where(
                inputs[column].notna(),
                None,
            )

        else:

            inputs[column] = (
                pd.to_numeric(
                    inputs[column],
                    errors="raise",
                )
                .replace([np.inf, -np.inf], np.nan)
                .astype("float64")
            )

    actual = data["electricity_kwh"].to_numpy(
        dtype=np.float64
    )

    return inputs, actual


from mlops.legacy_guard import ensure_legacy_v1_workflow


def validate_model_registry():
    """Validate registry identity and prediction consistency."""

    client = configure_mlflow()

    ensure_legacy_v1_workflow(
        client,
        "validate_model_registry",
    )
    run = initialize_run()

    registered = client.get_registered_model(
        REGISTERED_MODEL_NAME
    )

    version = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        MODEL_ALIAS,
    )

    version_uri = (
        f"models:/{REGISTERED_MODEL_NAME}/{version.version}"
    )

    alias_uri = (
        f"models:/{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}"
    )

    print("Loading original forecasting model...")

    original = EnergyForecaster()

    print("Loading registered model by version...")

    version_model = mlflow.pyfunc.load_model(
        version_uri
    )

    print("Loading registered model by alias...")

    alias_model = mlflow.pyfunc.load_model(
        alias_uri
    )

    inputs, actual = prepare_registry_validation_data()

    original_predictions = np.asarray(
        original.predict(inputs),
        dtype=np.float64,
    )

    version_predictions = np.asarray(
        version_model.predict(inputs),
        dtype=np.float64,
    )

    alias_predictions = np.asarray(
        alias_model.predict(inputs),
        dtype=np.float64,
    )

    def calculate_metrics(predictions):

        residuals = actual - predictions

        return {
            "MAE": float(
                np.mean(np.abs(residuals))
            ),
            "RMSE": float(
                np.sqrt(np.mean(residuals ** 2))
            ),
        }

    original_metrics = calculate_metrics(
        original_predictions
    )

    version_metrics = calculate_metrics(
        version_predictions
    )

    alias_metrics = calculate_metrics(
        alias_predictions
    )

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

    checks = {
        "Registered model name correct": (
            registered.name == REGISTERED_MODEL_NAME
        ),

        "Registry version correct": (
            str(version.version) == "1"
        ),

        "Registry status ready": (
            version.status == "READY"
        ),

        "Champion alias resolves correctly": (
            str(registered.aliases.get(MODEL_ALIAS))
            == str(version.version)
        ),

        "Application version preserved": (
            version.tags.get("application_model_version")
            == MODEL_VERSION
        ),

        "Model identity preserved": (
            version.tags.get("model_name") == MODEL_NAME
        ),

        "Run association correct": (
            version.run_id == run.info.run_id
        ),

        "Original model loaded": (
            original.model is not None
        ),

        "Version model loaded": (
            version_model is not None
        ),

        "Alias model loaded": (
            alias_model is not None
        ),

        "Historical test records available": (
            len(inputs) == 2208
        ),

        "Input feature count correct": (
            inputs.shape[1] == 47
        ),

        "Version signature available": (
            version_model.metadata.signature is not None
        ),

        "Alias signature available": (
            alias_model.metadata.signature is not None
        ),

        "Version signature feature count correct": (
            len(
                version_model.metadata.signature.inputs.inputs
            ) == 47
        ),

        "Version and alias signatures match": (
            version_model.metadata.signature.to_dict()
            == alias_model.metadata.signature.to_dict()
        ),

        "Original predictions finite": (
            np.isfinite(original_predictions).all()
        ),

        "Version predictions finite": (
            np.isfinite(version_predictions).all()
        ),

        "Alias predictions finite": (
            np.isfinite(alias_predictions).all()
        ),

        "Version predictions non-negative": (
            (version_predictions >= 0).all()
        ),

        "Alias predictions non-negative": (
            (alias_predictions >= 0).all()
        ),

        "Non-zero predictions available": (
            np.count_nonzero(alias_predictions) > 0
        ),

        "Original and version predictions match": (
            matches(
                original_predictions,
                version_predictions,
            )
        ),

        "Original and alias predictions match": (
            matches(
                original_predictions,
                alias_predictions,
            )
        ),

        "Version and alias predictions match": (
            matches(
                version_predictions,
                alias_predictions,
            )
        ),

        "Version MAE preserved": (
            np.isclose(
                original_metrics["MAE"],
                version_metrics["MAE"],
                rtol=1e-9,
                atol=1e-9,
            )
        ),

        "Alias MAE preserved": (
            np.isclose(
                original_metrics["MAE"],
                alias_metrics["MAE"],
                rtol=1e-9,
                atol=1e-9,
            )
        ),

        "Version RMSE preserved": (
            np.isclose(
                original_metrics["RMSE"],
                version_metrics["RMSE"],
                rtol=1e-9,
                atol=1e-9,
            )
        ),

        "Alias RMSE preserved": (
            np.isclose(
                original_metrics["RMSE"],
                alias_metrics["RMSE"],
                rtol=1e-9,
                atol=1e-9,
            )
        ),

        "No retraining performed": (
            version.tags.get("retraining_performed")
            == "false"
        ),

        "Production deployment not claimed": (
            version.tags.get("production_deployed")
            == "false"
        ),
    }

    print("\n" + "=" * 65)
    print("MLFLOW MODEL REGISTRY VALIDATION")
    print("=" * 65)

    for name, passed in checks.items():

        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("\nREGISTRY VALIDATION SUMMARY")
    print(f"Registered model: {REGISTERED_MODEL_NAME}")
    print(f"Registry version: {version.version}")
    print(f"Application version: {MODEL_VERSION}")
    print(f"Alias: {MODEL_ALIAS}")
    print(f"Test records: {len(inputs):,}")
    print(f"Input shape: {inputs.shape}")

    print("\nPREDICTION COMPARISON")

    print(
        "Original vs Version maximum difference: "
        f"{np.max(np.abs(original_predictions - version_predictions)):.12f}"
    )

    print(
        "Original vs Alias maximum difference: "
        f"{np.max(np.abs(original_predictions - alias_predictions)):.12f}"
    )

    print("\nHISTORICAL BUILDING PERFORMANCE")

    for name, metrics in [
        ("Original", original_metrics),
        ("Registry Version", version_metrics),
        ("Champion Alias", alias_metrics),
    ]:

        print(
            f"{name}: "
            f"MAE={metrics['MAE']:.6f} kWh | "
            f"RMSE={metrics['RMSE']:.6f} kWh"
        )

    print("\n" + "=" * 65)
    print(f"TOTAL: {sum(checks.values())}/{len(checks)} PASSED")

    assert all(checks.values()), (
        "Model registry validation failed."
    )

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=version.version,
        key="registry_validation_passed",
        value="true",
    )

    client.set_tag(
        run.info.run_id,
        "registry_validation_passed",
        "true",
    )

    print("MLFLOW MODEL REGISTRY VALIDATION COMPLETE")

    return checks


if __name__ == "__main__":
    validate_model_registry()
