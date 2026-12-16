
"""Reusable Energy Intelligence forecasting inference."""

import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class EnergyForecaster:

    def __init__(self, model_dir=None):

        if model_dir is None:
            model_dir = (
                Path(__file__).resolve().parents[1]
                / "models"
                / "forecasting"
            )

        self.model_dir = Path(model_dir)

        self.manifest = self._load_json(
            "model_manifest.json"
        )

        self._verify_artifacts()

        self.feature_config = self._load_json(
            "model_feature_config.json"
        )

        self.preprocessing_config = self._load_json(
            "preprocessing_config.json"
        )

        self.model = joblib.load(
            self.model_dir
            / "lightgbm_forecasting_v1.joblib"
        )

        self.feature_order = (
            self.feature_config["feature_order"]
        )

        if self.model.feature_name_ != self.feature_order:
            raise ValueError("Model feature order mismatch.")


    def _load_json(self, filename):

        with open(
            self.model_dir / filename,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)


    def _verify_artifacts(self):

        for filename, metadata in (
            self.manifest["artifacts"].items()
        ):

            path = self.model_dir / filename

            if not path.is_file():
                raise FileNotFoundError(path)

            sha256 = hashlib.sha256()

            with open(path, "rb") as file:
                for chunk in iter(
                    lambda: file.read(1024 * 1024), b""
                ):
                    sha256.update(chunk)

            if sha256.hexdigest() != metadata["sha256"]:
                raise ValueError(
                    f"Artifact integrity check failed: {filename}"
                )


    def prepare_features(self, data):

        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if data.empty:
            raise ValueError("Input data is empty.")

        if data.columns.duplicated().any():
            raise ValueError("Duplicate input columns detected.")

        missing_features = [
            col for col in self.feature_order
            if col not in data.columns
        ]

        if missing_features:
            raise ValueError(
                f"Missing required features: {missing_features}"
            )

        prepared = data[self.feature_order].copy()

        for col in self.feature_config["numerical_features"]:

            prepared[col] = (
                pd.to_numeric(
                    prepared[col],
                    errors="raise"
                )
                .replace([np.inf, -np.inf], np.nan)
                .astype("float32")
            )

        for col in self.feature_config["categorical_features"]:

            prepared[col] = pd.Categorical(
                prepared[col],
                categories=self.preprocessing_config[
                    "categorical_mappings"
                ][col],
                ordered=False
            )

        return prepared


    def predict(self, data):

        prepared = self.prepare_features(data)

        predictions = self.model.predict(prepared)

        if not np.isfinite(predictions).all():
            raise ValueError("Non-finite predictions detected.")

        return np.maximum(predictions, 0)


    def get_model_info(self):

        return {
            "model_name": self.manifest["model_name"],
            "model_version": self.manifest["model_version"],
            "forecast_horizon_hours": self.manifest[
                "forecast_horizon_hours"
            ],
            "input_features": len(self.feature_order),
            "target_column": self.manifest["target_column"]
        }
