"""Finalize the validated retrospective MLflow tracking run."""

from mlops.mlflow_config import (
    REGISTERED_MODEL_NAME,
    MODEL_VERSION,
    configure_mlflow,
)

from mlops.initialize_run import initialize_run


EXPECTED_RUN_ID = "2ea0672649e84e7ba3eb79481bf391f3"


from mlops.legacy_guard import ensure_legacy_v1_workflow


def finalize_mlflow_run():
    """Verify all completion requirements and finalize the run."""

    client = configure_mlflow()

    ensure_legacy_v1_workflow(
        client,
        "finalize_mlflow_run",
    )

    run = initialize_run()
    run_id = run.info.run_id

    version = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "champion",
    )

    required_tags = (
        "parameters_logged",
        "metrics_logged",
        "tracking_data_validated",
        "model_artifacts_uploaded",
        "evaluation_reports_uploaded",
        "artifact_integrity_validated",
        "model_registered",
        "registry_metadata_configured",
        "registry_validation_passed",
        "registry_integration_validated",
        "mlops_validation_reports_uploaded",
        "mlops_documentation_validated",
        "mlops_report_integrity_validated",
    )

    artifact_directories = {
        item.path
        for item in client.list_artifacts(run_id)
        if item.is_dir
    }

    checks = {
        "Expected tracking run identified": (
            run_id == EXPECTED_RUN_ID
        ),

        "Run status eligible for finalization": (
            run.info.status in {"RUNNING", "FINISHED"}
        ),

        "All 42 parameters preserved": (
            len(run.data.params) == 42
        ),

        "All 25 metrics preserved": (
            len(run.data.metrics) == 25
        ),

        "All artifact directories available": (
            {
                "forecasting_model",
                "evaluation_reports",
                "mlflow_model",
                "mlops_validation",
            }.issubset(artifact_directories)
        ),

        "Six original model artifacts available": (
            len(
                client.list_artifacts(
                    run_id,
                    "forecasting_model",
                )
            ) == 6
        ),

        "Fourteen evaluation reports available": (
            len(
                client.list_artifacts(
                    run_id,
                    "evaluation_reports",
                )
            ) == 14
        ),

        "Six MLOps validation reports available": (
            len(
                client.list_artifacts(
                    run_id,
                    "mlops_validation",
                )
            ) == 6
        ),

        "Registry model ready": (
            version.status == "READY"
        ),

        "Registry version correct": (
            str(version.version) == "1"
        ),

        "Application version correct": (
            version.tags.get(
                "application_model_version"
            ) == MODEL_VERSION
        ),

        "Registry source run correct": (
            version.run_id == run_id
        ),

        "Registry integration validated": (
            version.tags.get(
                "registry_integration_validated"
            ) == "true"
        ),

        "No retraining performed": (
            run.data.tags.get(
                "retraining_performed"
            ) == "false"
        ),

        "Production deployment not claimed": (
            version.tags.get(
                "production_deployed"
            ) == "false"
        ),
    }

    for tag in required_tags:

        checks[f"Completion tag verified: {tag}"] = (
            run.data.tags.get(tag) == "true"
        )

    print("\n" + "=" * 70)
    print("MLFLOW RUN PRE-FINALIZATION VALIDATION")
    print("=" * 70)

    for name, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'} | {name}"
        )

    assert all(checks.values()), (
        "Finalization requirements not satisfied. "
        "Run status has not been changed."
    )

    final_tags = {
        "import_status": "completed",
        "mlflow_integration_status": "completed",
        "mlflow_validation_status": "passed",
        "technical_validation_checks": "507",
        "documentation_validation_checks": "20",
        "report_upload_validation_checks": "27",
        "pre_finalization_cumulative_checks": "554",
        "manual_ui_validation_stages": "5",
        "deployment_scope": "Local Historical Demo",
        "production_deployed": "false",
    }

    for key, value in final_tags.items():

        client.set_tag(
            run_id,
            key,
            value,
        )

    print("\nFINALIZING TRACKING RUN")

    print(f"Previous status: {run.info.status}")

    if run.info.status != "FINISHED":

        client.set_terminated(
            run_id,
            status="FINISHED",
        )

    finalized = client.get_run(run_id)

    checks["Run successfully finalized"] = (
        finalized.info.status == "FINISHED"
    )

    checks["Run end time recorded"] = (
        finalized.info.end_time is not None
    )

    checks["Finalization metadata preserved"] = (
        all(
            finalized.data.tags.get(key) == value
            for key, value in final_tags.items()
        )
    )

    checks["Final parameter count preserved"] = (
        len(finalized.data.params) == 42
    )

    checks["Final metric count preserved"] = (
        len(finalized.data.metrics) == 25
    )

    final_version = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "champion",
    )

    checks["Champion alias preserved"] = (
        str(final_version.version) == "1"
    )

    checks["Registered model remains ready"] = (
        final_version.status == "READY"
    )

    print("\nPOST-FINALIZATION VALIDATION")

    for name in list(checks)[-7:]:

        print(
            f"{'PASS' if checks[name] else 'FAIL'} | {name}"
        )

    print("\nFINALIZATION SUMMARY")
    print(f"Run ID: {run_id}")
    print(f"Final run status: {finalized.info.status}")
    print(f"Registered model: {REGISTERED_MODEL_NAME}")
    print(f"Registry version: {final_version.version}")
    print(f"Application version: {MODEL_VERSION}")
    print("Alias: champion")
    print(f"Registry status: {final_version.status}")
    print(f"Parameters: {len(finalized.data.params)}")
    print(f"Metrics: {len(finalized.data.metrics)}")

    print("\n" + "=" * 70)

    print(
        f"TOTAL: {sum(checks.values())}"
        f"/{len(checks)} PASSED"
    )

    assert all(checks.values()), (
        "Post-finalization validation failed."
    )

    print("MLFLOW RUN FINALIZATION COMPLETE")

    return checks


if __name__ == "__main__":
    finalize_mlflow_run()
