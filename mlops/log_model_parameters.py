"""Log existing forecasting model parameters to MLflow."""

import json

from mlflow.entities import Param

from src.forecasting import EnergyForecaster

from mlops.initialize_run import initialize_run

from mlops.mlflow_config import (
    MODEL_DIR,
    REPORTS_DIR,
    configure_mlflow,
)


def collect_model_parameters():
    """Collect parameters from verified model artifacts."""

    forecaster = EnergyForecaster()

    manifest = json.loads(
        (MODEL_DIR / "model_manifest.json").read_text()
    )

    metadata = json.loads(
        (REPORTS_DIR / "evaluation_metadata.json").read_text()
    )

    model_info = forecaster.get_model_info()

    if metadata["selected_model"] != model_info["model_name"]:
        raise ValueError("Model metadata mismatch.")

    if metadata["input_features"] != model_info["input_features"]:
        raise ValueError("Feature count mismatch.")

    if metadata["forecast_horizon_hours"] != model_info["forecast_horizon_hours"]:
        raise ValueError("Forecast horizon mismatch.")

    if metadata["target"] != model_info["target_column"]:
        raise ValueError("Target column mismatch.")

    parameters = {
        f"lgbm_{key}": value
        for key, value in forecaster.model.get_params().items()
    }

    parameters.update({
        "model_name": model_info["model_name"],
        "model_version": model_info["model_version"],
        "model_framework": manifest["model_framework"],
        "model_type": manifest["model_type"],
        "forecast_horizon_hours": model_info["forecast_horizon_hours"],
        "target_column": model_info["target_column"],
        "input_features": model_info["input_features"],
        "training_iterations": manifest["training_iterations"],
        "training_records": metadata["training_records"],
        "validation_records": metadata["validation_records"],
        "test_evaluation_records": metadata["test_evaluation_records"],
        "selection_criterion": metadata["selection_criterion"],
        "reference_model": metadata["reference_model"],
        "building_categories": metadata["building_categories"],
        "chronological_split": metadata["evaluation_policy"]["chronological_split"],
        "test_based_tuning": metadata["evaluation_policy"]["test_based_tuning"],
        "mase_seasonal_period": metadata["evaluation_policy"]["mase_seasonal_period"],
        "retraining_performed": False,
    })

    return {
        key: str(value)
        for key, value in parameters.items()
    }


def log_model_parameters():
    """Log model parameters without retraining."""

    client = configure_mlflow()
    run = initialize_run()

    run_id = run.info.run_id

    parameters = collect_model_parameters()

    existing = client.get_run(run_id).data.params

    for key, value in parameters.items():
        if key in existing and existing[key] != value:
            raise ValueError(
                f"Existing parameter mismatch: {key}"
            )

    missing = [
        Param(key, value)
        for key, value in parameters.items()
        if key not in existing
    ]

    if missing:
        client.log_batch(
            run_id=run_id,
            params=missing,
        )

    stored = client.get_run(run_id).data.params

    for key, value in parameters.items():
        if stored.get(key) != value:
            raise RuntimeError(
                f"Parameter logging failed: {key}"
            )

    client.set_tag(
        run_id,
        "parameters_logged",
        "true",
    )

    return run_id, parameters


if __name__ == "__main__":
    run_id, parameters = log_model_parameters()

    print("\nMODEL PARAMETER LOGGING")
    print(f"Run ID: {run_id}")
    print(f"Logged parameters: {len(parameters)}")

    for key, value in sorted(parameters.items()):
        print(f"{key}: {value}")

    print("\nMODEL PARAMETER LOGGING COMPLETE")
