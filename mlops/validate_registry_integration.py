"""Validate the complete MLflow registry integration."""

import json

import numpy as np
import pandas as pd

from src.forecasting import EnergyForecaster

from mlops.mlflow_config import (
    PROJECT_ROOT,
    MODEL_NAME,
    MODEL_VERSION,
    REGISTERED_MODEL_NAME,
    configure_mlflow,
)

from mlops.initialize_run import initialize_run

from mlops.registry_inference import RegistryForecaster

from mlops.validate_model_registry import (
    prepare_registry_validation_data,
)


from mlops.legacy_guard import ensure_legacy_v1_workflow


def validate_registry_integration():
    """Validate tracking, registry, inference and benchmark reports."""

    client = configure_mlflow()

    ensure_legacy_v1_workflow(
        client,
        "validate_registry_integration",
    )

    run = initialize_run()

    run_id = run.info.run_id

    registry = RegistryForecaster()
    original = EnergyForecaster()

    version = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "champion",
    )

    versions = client.search_model_versions(
        f"name = '{REGISTERED_MODEL_NAME}'"
    )

    inputs, actual = prepare_registry_validation_data()

    expected = original.predict(inputs)
    predictions = registry.predict(inputs)

    report_dir = PROJECT_ROOT / "reports" / "mlops"

    multi_building = pd.read_csv(
        report_dir
        / "multi_building_inference_validation.csv"
    )

    performance = pd.read_csv(
        report_dir
        / "inference_performance_validation.csv"
    )

    loading = pd.read_csv(
        report_dir
        / "model_loading_performance.csv"
    )

    registry_performance = performance.loc[
        performance["model_source"] == "Registry"
    ]

    model_artifacts = client.list_artifacts(
        run_id,
        "forecasting_model",
    )

    evaluation_reports = client.list_artifacts(
        run_id,
        "evaluation_reports",
    )

    package_artifacts = client.list_artifacts(
        run_id,
        "mlflow_model",
    )

    package_names = {
        item.path.split("/")[-1]
        for item in package_artifacts
    }

    mae = float(
        np.mean(np.abs(actual - predictions))
    )

    rmse = float(
        np.sqrt(
            np.mean((actual - predictions) ** 2)
        )
    )

    checks = {
        "Tracking run available": (
            run.info.run_id == run_id
        ),

        "Model parameters preserved": (
            len(run.data.params) == 42
        ),

        "Evaluation metrics preserved": (
            len(run.data.metrics) == 25
        ),

        "Original model artifacts preserved": (
            len(model_artifacts) == 6
        ),

        "Evaluation reports preserved": (
            len(evaluation_reports) == 14
        ),

        "MLflow model package available": (
            "MLmodel" in package_names
        ),

        "Package requirements available": (
            "requirements.txt" in package_names
        ),

        "Artifact integrity validated": (
            run.data.tags.get(
                "artifact_integrity_validated"
            ) == "true"
        ),

        "Tracking data validated": (
            run.data.tags.get(
                "tracking_data_validated"
            ) == "true"
        ),

        "Registered model name correct": (
            version.name == REGISTERED_MODEL_NAME
        ),

        "Registry version correct": (
            str(version.version) == "1"
        ),

        "Application version correct": (
            registry.application_version == MODEL_VERSION
        ),

        "Model identity correct": (
            registry.model_name == MODEL_NAME
        ),

        "Registry status ready": (
            version.status == "READY"
        ),

        "Single registered version available": (
            len(versions) == 1
        ),

        "Source run association correct": (
            version.run_id == run_id
        ),

        "Champion alias resolves correctly": (
            registry.registry_version
            == str(version.version)
        ),

        "Registry validation documented": (
            version.tags.get(
                "registry_validation_passed"
            ) == "true"
        ),

        "Registry metadata configured": (
            run.data.tags.get(
                "registry_metadata_configured"
            ) == "true"
        ),

        "Input schema preserved": (
            len(registry.feature_order) == 47
        ),

        "Historical test records available": (
            len(inputs) == 2208
        ),

        "Predictions finite": (
            np.isfinite(predictions).all()
        ),

        "Predictions non-negative": (
            (predictions >= 0).all()
        ),

        "Original predictions preserved": (
            np.allclose(
                expected,
                predictions,
                rtol=1e-9,
                atol=1e-9,
            )
        ),

        "Multi-building report covers 19 sites": (
            multi_building["site_id"].nunique() == 19
        ),

        "Multi-building report covers 95 buildings": (
            multi_building["buildings"].sum() == 95
        ),

        "Multi-building record count correct": (
            multi_building["records"].sum() == 15960
        ),

        "All site predictions consistent": (
            multi_building[
                "predictions_match"
            ].eq(True).all()
        ),

        "Performance scenarios complete": (
            len(performance) == 12
        ),

        "Timed inference operations complete": (
            performance["repeats"].sum() == 60
        ),

        "All benchmark predictions consistent": (
            performance[
                "predictions_consistent"
            ].eq(True).all()
        ),

        "Large batch benchmark available": (
            registry_performance[
                "batch_size"
            ].eq(10000).any()
        ),

        "Loading performance report complete": (
            set(loading["model_source"])
            == {"Original", "Registry"}
            and len(loading) == 2
        ),

        "No retraining performed": (
            version.tags.get(
                "retraining_performed"
            ) == "false"
        ),

        "Production deployment not claimed": (
            version.tags.get(
                "production_deployed"
            ) == "false"
        ),
    }

    print("\n" + "=" * 70)
    print("FINAL REGISTRY INTEGRATION VALIDATION")
    print("=" * 70)

    for name, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'} | {name}"
        )

    print("\nINTEGRATION SUMMARY")
    print(f"Run ID: {run_id}")
    print(f"Registered model: {REGISTERED_MODEL_NAME}")
    print(f"Registry version: {version.version}")
    print(f"Application version: {MODEL_VERSION}")
    print("Alias: champion")
    print(f"Test records: {len(inputs):,}")
    print(f"Historical building MAE: {mae:.6f} kWh")
    print(f"Historical building RMSE: {rmse:.6f} kWh")

    print(
        "Maximum prediction difference: "
        f"{np.max(np.abs(expected - predictions)):.12f}"
    )

    print("\n" + "=" * 70)
    print(
        f"TOTAL: {sum(checks.values())}"
        f"/{len(checks)} PASSED"
    )

    assert all(checks.values()), (
        "Final registry integration validation failed."
    )

    summary = {
        "registered_model": REGISTERED_MODEL_NAME,
        "registry_version": str(version.version),
        "application_version": MODEL_VERSION,
        "alias": "champion",
        "run_id": run_id,
        "validation_passed": True,
        "checks_passed": int(sum(checks.values())),
        "total_checks": len(checks),
        "historical_test_records": len(inputs),
        "historical_building_mae_kwh": mae,
        "historical_building_rmse_kwh": rmse,
        "maximum_prediction_difference": float(
            np.max(np.abs(expected - predictions))
        ),
        "multi_building_sites": 19,
        "multi_building_count": 95,
        "multi_building_records": 15960,
        "benchmark_scenarios": len(performance),
        "timed_inference_operations": int(
            performance["repeats"].sum()
        ),
        "retraining_performed": False,
        "production_deployed": False,
        "checks": {
            name: bool(passed)
            for name, passed in checks.items()
        },
    }

    report_path = (
        report_dir
        / "registry_integration_validation.json"
    )

    report_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    client.set_tag(
        run_id,
        "registry_integration_validated",
        "true",
    )

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=version.version,
        key="registry_integration_validated",
        value="true",
    )

    print(f"\nReport saved: {report_path}")

    print("FINAL REGISTRY INTEGRATION VALIDATION COMPLETE")

    return checks


if __name__ == "__main__":
    validate_registry_integration()
