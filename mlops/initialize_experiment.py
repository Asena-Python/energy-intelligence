"""Initialize the Energy Intelligence MLflow experiment."""

from mlops.mlflow_config import (
    PROJECT_NAME,
    EXPERIMENT_NAME,
    configure_mlflow,
)


def initialize_experiment():
    """Create or retrieve the forecasting experiment."""

    client = configure_mlflow()

    experiment = client.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:
        experiment_id = client.create_experiment(
            name=EXPERIMENT_NAME,
            tags={
                "project": PROJECT_NAME,
                "domain": "Energy Management",
                "task": "Electricity Consumption Forecasting",
                "framework": "LightGBM",
                "forecast_horizon_hours": "1",
                "dataset": "Building Data Genome Project 2",
                "evaluation_strategy": "Chronological Split",
                "mlflow_workflow": "Retrospective Model Tracking",
                "mlflow.note.content": (
                    "One-hour-ahead electricity consumption "
                    "forecasting for building energy intelligence. "
                    "Existing trained models and historical "
                    "evaluation results are tracked without retraining."
                ),
            },
        )

        print("New experiment created.")

    else:
        experiment_id = experiment.experiment_id
        print("Existing experiment retrieved.")

    return client.get_experiment(experiment_id)


if __name__ == "__main__":
    experiment = initialize_experiment()

    print("\nEXPERIMENT INFORMATION")
    print(f"Name: {experiment.name}")
    print(f"Experiment ID: {experiment.experiment_id}")
    print(f"Artifact location: {experiment.artifact_location}")
    print(f"Lifecycle stage: {experiment.lifecycle_stage}")
