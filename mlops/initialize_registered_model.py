"""Initialize the Energy Intelligence registered model."""

from mlflow.exceptions import MlflowException

from mlops.mlflow_config import (
    PROJECT_NAME,
    REGISTERED_MODEL_NAME,
    configure_mlflow,
)


MODEL_DESCRIPTION = (
    "One-hour-ahead electricity consumption forecasting "
    "for building energy intelligence. "
    "The model supports historical energy forecasting, "
    "anomaly detection and engineering inspection "
    "prioritization workflows. "
    "Forecast deviations do not directly establish "
    "equipment faults or energy waste."
)


def initialize_registered_model():
    """Create or retrieve the registered forecasting model."""

    client = configure_mlflow()

    try:

        model = client.get_registered_model(
            REGISTERED_MODEL_NAME
        )

        print("Existing registered model retrieved.")

    except MlflowException as error:

        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise

        model = client.create_registered_model(
            name=REGISTERED_MODEL_NAME,
            description=MODEL_DESCRIPTION,
            tags={
                "project": PROJECT_NAME,
                "domain": "Energy Management",
                "framework": "LightGBM",
                "task": "Regression",
                "target": "electricity_kwh",
                "forecast_horizon_hours": "1",
                "dataset": "Building Data Genome Project 2",
                "model_owner": "Energy Intelligence",
                "deployment_scope": "Local Historical Demo",
            },
        )

        print("New registered model created.")

    return client.get_registered_model(
        REGISTERED_MODEL_NAME
    )


if __name__ == "__main__":

    model = initialize_registered_model()

    print("\nREGISTERED MODEL INFORMATION")
    print(f"Name: {model.name}")
    print(f"Description: {model.description}")
    print(f"Tags: {model.tags}")

    print("\nREGISTERED MODEL INITIALIZATION COMPLETE")
