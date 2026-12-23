"""Initialize the retrospective forecasting model run."""

import json

from mlops.mlflow_config import (
    PROJECT_NAME,
    MODEL_NAME,
    MODEL_VERSION,
    MODEL_DIR,
    configure_mlflow,
)

from mlops.initialize_experiment import initialize_experiment


RUN_NAME = f"{MODEL_NAME}_v{MODEL_VERSION}"


def initialize_run():
    """Create or retrieve the existing model tracking run."""

    client = configure_mlflow()
    experiment = initialize_experiment()

    manifest = json.loads(
        (MODEL_DIR / "model_manifest.json").read_text()
    )

    if manifest["model_name"] != MODEL_NAME:
        raise ValueError("Model name mismatch.")

    if manifest["model_version"] != MODEL_VERSION:
        raise ValueError("Model version mismatch.")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            f"tags.model_name = '{MODEL_NAME}' AND "
            f"tags.model_version = '{MODEL_VERSION}'"
        ),
    )

    if len(runs) > 1:
        raise RuntimeError("Duplicate model runs detected.")

    if runs:
        run = runs[0]
        print("Existing model run retrieved.")

    else:
        run = client.create_run(
            experiment_id=experiment.experiment_id,
            run_name=RUN_NAME,
            tags={
                "project": PROJECT_NAME,
                "model_name": MODEL_NAME,
                "model_version": MODEL_VERSION,
                "framework": "LightGBM",
                "model_type": "LGBMRegressor",
                "run_type": "Retrospective Model Import",
                "retraining_performed": "false",
                "original_model_created_at_utc": (
                    manifest["created_at_utc"]
                ),
                "forecast_horizon_hours": "1",
                "target": "electricity_kwh",
                "import_status": "initialized",
                "mlflow.note.content": (
                    "Retrospective import of the existing "
                    "trained forecasting model and historical "
                    "evaluation results. No retraining performed."
                ),
            },
        )

        print("New model run created.")

    return client.get_run(run.info.run_id)


if __name__ == "__main__":
    run = initialize_run()

    print("\nMODEL RUN INFORMATION")
    print(f"Run name: {run.info.run_name}")
    print(f"Run ID: {run.info.run_id}")
    print(f"Experiment ID: {run.info.experiment_id}")
    print(f"Status: {run.info.status}")
    print(f"Artifact URI: {run.info.artifact_uri}")
