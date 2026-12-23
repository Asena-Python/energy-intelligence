"""Centralized inference service for the registered forecasting model."""

import mlflow.pyfunc
import numpy as np
import pandas as pd

from mlops.mlflow_config import (
    REGISTERED_MODEL_NAME,
    configure_mlflow,
)

from mlops.configure_model_alias import MODEL_ALIAS


class RegistryForecaster:
    """Load and serve a validated MLflow model version."""

    def __init__(self, alias=MODEL_ALIAS):

        self.client = configure_mlflow()
        self.alias = alias

        version = self.client.get_model_version_by_alias(
            REGISTERED_MODEL_NAME,
            alias,
        )

        if version.status != "READY":
            raise RuntimeError(
                "Registered model is not ready."
            )

        if version.tags.get(
            "registry_validation_passed"
        ) != "true":
            raise RuntimeError(
                "Registered model has not been validated."
            )

        self.registry_version = str(version.version)

        self.application_version = version.tags[
            "application_model_version"
        ]

        self.model_name = version.tags["model_name"]

        self.model_uri = (
            f"models:/{REGISTERED_MODEL_NAME}/"
            f"{self.registry_version}"
        )

        self.model = mlflow.pyfunc.load_model(
            self.model_uri
        )

        schema = self.model.metadata.signature.inputs

        self.feature_order = [
            item.name for item in schema.inputs
        ]

        self.categorical_features = [
            item.name for item in schema.inputs
            if item.type.name == "string"
        ]

        self.numerical_features = [
            column for column in self.feature_order
            if column not in self.categorical_features
        ]

    def prepare_features(self, data):
        """Prepare inputs according to the registered schema."""

        if not isinstance(data, pd.DataFrame):
            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        if data.empty:
            raise ValueError("Input data is empty.")

        if data.columns.duplicated().any():
            raise ValueError("Duplicate columns detected.")

        missing = [
            column for column in self.feature_order
            if column not in data.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required features: {missing}"
            )

        inputs = data[self.feature_order].copy()

        for column in self.categorical_features:

            inputs[column] = inputs[column].astype(object)

            inputs[column] = inputs[column].where(
                inputs[column].notna(),
                None,
            )

        for column in self.numerical_features:

            inputs[column] = (
                pd.to_numeric(
                    inputs[column],
                    errors="raise",
                )
                .replace([np.inf, -np.inf], np.nan)
                .astype("float64")
            )

        return inputs

    def predict(self, data):
        """Generate validated electricity consumption predictions."""

        inputs = self.prepare_features(data)

        predictions = np.asarray(
            self.model.predict(inputs),
            dtype=np.float64,
        )

        if predictions.shape != (len(inputs),):
            raise RuntimeError(
                "Unexpected prediction shape."
            )

        if not np.isfinite(predictions).all():
            raise RuntimeError(
                "Non-finite predictions detected."
            )

        if (predictions < 0).any():
            raise RuntimeError(
                "Negative predictions detected."
            )

        return predictions

    def get_model_info(self):
        """Return resolved model identity and schema information."""

        return {
            "registered_model": REGISTERED_MODEL_NAME,
            "model_name": self.model_name,
            "registry_version": self.registry_version,
            "application_version": self.application_version,
            "alias": self.alias,
            "model_uri": self.model_uri,
            "input_features": len(self.feature_order),
            "numerical_features": len(
                self.numerical_features
            ),
            "categorical_features": len(
                self.categorical_features
            ),
        }
