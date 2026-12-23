"""Initialize a separate MLflow run for packaging correction."""

from mlops.mlflow_config import (
    configure_mlflow,
    EXPERIMENT_NAME,
    REGISTERED_MODEL_NAME,
    MODEL_NAME,
    MODEL_VERSION,
)

from mlops.package_portable_model import (
    PACKAGING_REVISION,
    PORTABLE_PACKAGE_DIR,
)


ORIGINAL_RUN_ID = "2ea0672649e84e7ba3eb79481bf391f3"

RUN_NAME = (
    f"{MODEL_NAME}_v{MODEL_VERSION}"
    f"_Packaging_r{PACKAGING_REVISION}"
)


def initialize_packaging_run():
    """Create or retrieve the packaging correction run."""

    client = configure_mlflow()

    experiment = client.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:
        raise RuntimeError(
            "Original experiment not found."
        )

    original_run = client.get_run(
        ORIGINAL_RUN_ID
    )

    original_version = client.get_model_version(
        REGISTERED_MODEL_NAME,
        "1",
    )

    assert original_run.info.status == "FINISHED"
    assert original_version.run_id == ORIGINAL_RUN_ID
    assert original_version.status == "READY"
    assert PORTABLE_PACKAGE_DIR.is_dir()

    tags = {
        "project": "Energy Intelligence",
        "model_name": MODEL_NAME,
        "application_model_version": MODEL_VERSION,
        "packaging_revision": str(PACKAGING_REVISION),
        "run_type": "Model Packaging Correction",
        "framework": "LightGBM",
        "source_run_id": ORIGINAL_RUN_ID,
        "source_registry_version": "1",
        "forecast_horizon_hours": "1",
        "target": "electricity_kwh",
        "retraining_performed": "false",
        "model_weights_changed": "false",
        "production_deployed": "false",
        "deployment_scope": "Local Historical Demo",
        "packaging_correction": "Preserve Python package paths",
        "packaging_status": "initialized",
        "mlflow.note.content": (
            "Corrects Python module portability without "
            "retraining or modifying the original model. "
            "Original evaluation metrics remain associated "
            "with the source training-model import run."
        ),
    }

    existing_runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            f"tags.mlflow.runName = '{RUN_NAME}'"
        ),
    )

    if len(existing_runs) > 1:
        raise RuntimeError(
            "Duplicate packaging correction runs detected."
        )

    if existing_runs:

        run = existing_runs[0]

        print("Existing packaging run retrieved.")

    else:

        run = client.create_run(
            experiment_id=experiment.experiment_id,
            run_name=RUN_NAME,
            tags=tags,
        )

        print("New packaging correction run created.")

    run = client.get_run(run.info.run_id)

    champion = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "champion",
    )

    versions = client.search_model_versions(
        f"name = '{REGISTERED_MODEL_NAME}'"
    )

    checks = {
        "Packaging run available": (
            run is not None
        ),

        "Separate run ID": (
            run.info.run_id != ORIGINAL_RUN_ID
        ),

        "Experiment preserved": (
            run.info.experiment_id
            == experiment.experiment_id
        ),

        "Run name correct": (
            run.data.tags.get("mlflow.runName")
            == RUN_NAME
        ),

        "Packaging run active": (
            run.info.status == "RUNNING"
        ),

        "Application version preserved": (
            run.data.tags.get("application_model_version")
            == MODEL_VERSION
        ),

        "Packaging revision correct": (
            run.data.tags.get("packaging_revision")
            == str(PACKAGING_REVISION)
        ),

        "Source run linked": (
            run.data.tags.get("source_run_id")
            == ORIGINAL_RUN_ID
        ),

        "Source registry version linked": (
            run.data.tags.get("source_registry_version")
            == "1"
        ),

        "Original run still finished": (
            client.get_run(
                ORIGINAL_RUN_ID
            ).info.status == "FINISHED"
        ),

        "Original parameters preserved": (
            len(client.get_run(
                ORIGINAL_RUN_ID
            ).data.params) == 42
        ),

        "Original metrics preserved": (
            len(client.get_run(
                ORIGINAL_RUN_ID
            ).data.metrics) == 25
        ),

        "No retraining performed": (
            run.data.tags.get("retraining_performed")
            == "false"
        ),

        "Model weights unchanged": (
            run.data.tags.get("model_weights_changed")
            == "false"
        ),

        "Champion alias unchanged": (
            str(champion.version) == "1"
        ),

        "Registry version count unchanged": (
            len(versions) == 1
        ),

        "Production deployment not claimed": (
            run.data.tags.get("production_deployed")
            == "false"
        ),
    }

    print("\n" + "=" * 65)
    print("PACKAGING CORRECTION RUN VALIDATION")
    print("=" * 65)

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("\nPACKAGING RUN SUMMARY")
    print("Run name:", RUN_NAME)
    print("New run ID:", run.info.run_id)
    print("Original run ID:", ORIGINAL_RUN_ID)
    print("Run status:", run.info.status)
    print("Application version:", MODEL_VERSION)
    print("Packaging revision:", PACKAGING_REVISION)
    print("Champion version:", champion.version)
    print("Registry versions:", len(versions))

    print("\n" + "=" * 65)

    print(
        f"TOTAL: {sum(checks.values())}"
        f"/{len(checks)} PASSED"
    )

    assert all(checks.values()), (
        "Packaging run validation failed."
    )

    print("PACKAGING CORRECTION RUN INITIALIZED")

    return run


if __name__ == "__main__":

    initialize_packaging_run()
