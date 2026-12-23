"""Configure the forecasting model alias and registry metadata."""

from mlops.mlflow_config import (
    MODEL_NAME,
    MODEL_VERSION,
    REGISTERED_MODEL_NAME,
    configure_mlflow,
)

from mlops.initialize_run import initialize_run


MODEL_ALIAS = "champion"


from mlops.legacy_guard import ensure_legacy_v1_workflow


def configure_model_alias():
    """Assign the selected model alias and document its metadata."""

    client = configure_mlflow()

    ensure_legacy_v1_workflow(
        client,
        "configure_model_alias",
    )
    run = initialize_run()

    versions = client.search_model_versions(
        f"name = '{REGISTERED_MODEL_NAME}'"
    )

    matching = [
        version for version in versions
        if version.tags.get(
            "application_model_version"
        ) == MODEL_VERSION
    ]

    if len(matching) != 1:
        raise RuntimeError(
            "Expected exactly one application model version."
        )

    version = matching[0]

    if version.status != "READY":
        raise RuntimeError("Model version is not ready.")

    if version.run_id != run.info.run_id:
        raise RuntimeError("Model version run mismatch.")

    metrics = run.data.metrics

    description = f"""
# Energy Intelligence Forecasting Model

## Model Information

- Model: {MODEL_NAME}
- Application version: {MODEL_VERSION}
- Registry version: {version.version}
- Framework: LightGBM
- Model flavor: MLflow PyFunc
- Input features: 47
- Forecast horizon: 1 hour
- Target: electricity_kwh

## Historical Test Performance

- MAE: {metrics['test_mae_kwh']:.4f} kWh
- RMSE: {metrics['test_rmse_kwh']:.4f} kWh
- Median building MASE: {metrics['test_median_building_mase']:.4f}
- Conventional MASE: {metrics['test_conventional_mase']:.4f}
- Common test observations: {int(metrics['test_evaluation_records']):,}

## Model Selection

Selected using chronological validation MAE.

Reference model: Seasonal Naive 24h.

The existing trained model was imported into MLflow
without retraining.

## Intended Use

- Building electricity consumption forecasting
- Historical anomaly detection
- Engineering inspection prioritization

## Known Limitations

- Historical dataset, not live meter integration.
- One-hour-ahead forecasting only.
- Conventional MASE is sensitive to near-zero scales.
- Extreme consumption changes may be difficult to predict.
- Forecast deviations do not establish equipment faults.
- Forecast improvements do not represent energy savings.
- Production deployment has not been validated.
""".strip()

    client.update_model_version(
        name=REGISTERED_MODEL_NAME,
        version=version.version,
        description=description,
    )

    tags = {
        "model_name": MODEL_NAME,
        "application_model_version": MODEL_VERSION,
        "model_flavor": "PyFunc",
        "input_features": "47",
        "numerical_features": "43",
        "categorical_features": "4",
        "target": "electricity_kwh",
        "forecast_horizon_hours": "1",
        "selection_criterion": "Validation MAE",
        "evaluation_strategy": "Chronological Split",
        "reference_model": "Seasonal_Naive_24h",
        "dataset": "Building Data Genome Project 2",
        "test_mae_kwh": str(metrics["test_mae_kwh"]),
        "test_rmse_kwh": str(metrics["test_rmse_kwh"]),
        "test_median_building_mase": str(
            metrics["test_median_building_mase"]
        ),
        "artifact_integrity_validated": "true",
        "retraining_performed": "false",
        "deployment_scope": "Local Historical Demo",
        "production_deployed": "false",
        "lifecycle_status": "Selected",
    }

    for key, value in tags.items():

        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME,
            version=version.version,
            key=key,
            value=value,
        )

    registered = client.get_registered_model(
        REGISTERED_MODEL_NAME
    )

    current_alias = registered.aliases.get(MODEL_ALIAS)

    if (
        current_alias is not None
        and str(current_alias) != str(version.version)
    ):
        raise RuntimeError(
            "Champion alias points to another version. "
            "Explicit promotion approval is required."
        )

    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias=MODEL_ALIAS,
        version=version.version,
    )

    client.set_tag(
        run.info.run_id,
        "registry_model_alias",
        MODEL_ALIAS,
    )

    client.set_tag(
        run.info.run_id,
        "registry_metadata_configured",
        "true",
    )

    return client.get_model_version(
        REGISTERED_MODEL_NAME,
        version.version,
    )


if __name__ == "__main__":

    version = configure_model_alias()

    print("\nMODEL ALIAS AND METADATA SUMMARY")
    print(f"Registered model: {version.name}")
    print(f"Registry version: {version.version}")
    print(f"Application version: {MODEL_VERSION}")
    print(f"Alias: {MODEL_ALIAS}")
    print(f"Status: {version.status}")

    print(
        f"Model URI: models:/"
        f"{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}"
    )

    print("\nMODEL ALIAS AND METADATA CONFIGURATION COMPLETE")
