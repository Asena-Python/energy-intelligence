"""MLflow PyFunc wrapper for the Energy Intelligence model."""

from pathlib import Path

import mlflow.pyfunc
import numpy as np
import pandas as pd

from src.forecasting import EnergyForecaster


class EnergyForecastingPyFunc(mlflow.pyfunc.PythonModel):
    """Expose the existing forecasting service through MLflow."""

    def load_context(self, context):
        """Load verified model artifacts from the MLflow package."""

        model_dir = Path(
            context.artifacts["forecasting_model"]
        )

        self.forecaster = EnergyForecaster(
            model_dir=model_dir
        )

    def predict(self, context, model_input, params=None):
        """Generate electricity consumption predictions."""

        if not isinstance(model_input, pd.DataFrame):
            raise TypeError(
                "Model input must be a pandas DataFrame."
            )

        predictions = np.asarray(
            self.forecaster.predict(model_input),
            dtype=np.float64,
        )

        if predictions.ndim != 1:
            raise RuntimeError(
                "Unexpected prediction dimensions."
            )

        if len(predictions) != len(model_input):
            raise RuntimeError(
                "Prediction count mismatch."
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
