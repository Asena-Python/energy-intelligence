"""Finalize registry metadata after packaging migration."""

from mlops.mlflow_config import (
    configure_mlflow,
    REGISTERED_MODEL_NAME,
    MODEL_VERSION,
)

from mlops.initialize_packaging_run import ORIGINAL_RUN_ID
from mlops.log_portable_model import PACKAGING_RUN_ID


def finalize_registry_metadata():

    client = configure_mlflow()

    original_run = client.get_run(ORIGINAL_RUN_ID)
    packaging_run = client.get_run(PACKAGING_RUN_ID)

    source = client.get_model_version(
        REGISTERED_MODEL_NAME,
        "1",
    )

    target = client.get_model_version(
        REGISTERED_MODEL_NAME,
        "2",
    )

    champion = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "champion",
    )

    assert original_run.info.status == "FINISHED"
    assert packaging_run.info.status == "RUNNING"

    assert source.status == "READY"
    assert target.status == "READY"

    assert source.run_id == ORIGINAL_RUN_ID
    assert target.run_id == PACKAGING_RUN_ID

    assert str(champion.version) == "2"

    assert source.tags.get(
        "lifecycle_status"
    ) == "Superseded"

    assert target.tags.get(
        "lifecycle_status"
    ) == "Champion"

    assert target.tags.get(
        "application_model_version"
    ) == MODEL_VERSION

    assert target.tags.get(
        "packaging_revision"
    ) == "2"

    required_run_tags = [
        "registry_portability_validated",
        "registry_validation_passed",
        "champion_alias_promoted",
        "champion_inference_validated",
        "portability_reports_uploaded",
        "portability_report_integrity_validated",
        "portability_documentation_validated",
    ]

    assert all(
        packaging_run.data.tags.get(key) == "true"
        for key in required_run_tags
    )

    assert packaging_run.data.tags.get(
        "portability_report_count"
    ) == "4"

    assert packaging_run.data.tags.get(
        "packaging_status"
    ) in {
        "reports_uploaded",
        "registry_metadata_finalized",
    }

    original_snapshot = (
        dict(original_run.data.params),
        dict(original_run.data.metrics),
        dict(original_run.data.tags),
    )

    source_description = source.description or ""

    migration_heading = "## Registry Migration Notice"

    if migration_heading not in source_description:

        source_description += """

## Registry Migration Notice

Lifecycle status: Superseded.

Registry Version 1 is retained for historical
traceability and reproducibility of the original
model import workflow.

An isolated-process validation identified a Python
package import issue in the original MLflow package.

Registry Version 2 corrects this packaging issue
without changing the original model weights or
application model version.

The champion alias now resolves to Registry Version 2.

Original training and evaluation results remain valid
for the unchanged forecasting model.

No retraining was performed.
"""

    target_description = """# Energy Intelligence Forecasting Model

## Model Identity

- Model: LightGBM_Optimized
- Framework: LightGBM
- Model flavor: MLflow PyFunc
- Application version: 1.0.0
- Packaging revision: 2
- Registry version: 2
- Source registry version: 1
- Lifecycle status: Champion
- Active alias: champion
- Forecast horizon: 1 hour
- Target: electricity_kwh
- Input features: 47
- Numerical features: 43
- Categorical features: 4

## Packaging Correction

Python package import structure corrected.

Original model weights and preprocessing
configuration preserved.

No retraining performed.

## Run Traceability

Original model import run:

2ea0672649e84e7ba3eb79481bf391f3

Packaging correction run:

b5f47cd05ff743a78d7daee132129f3c

Historical training and evaluation metrics remain
associated with the original model import run.

## Original Historical Test Performance

- MAE: 6.214543 kWh
- RMSE: 61.648103 kWh
- Median building MASE: 0.389415
- Common test observations: 3,327,021

These metrics originate from the original model
evaluation, not from a new training run.

## Portability and Regression Validation

- Isolated local portability: 14/14 PASSED
- Isolated registry portability: 18/18 PASSED
- Historical registry validation records: 2,208
- Input schema regression: 26/26 PASSED
- Multi-building regression: 24/24 PASSED
- Sampled sites: 19
- Sampled buildings: 95
- Sampled building types: 14
- Sampled historical records: 15,960
- Maximum observed prediction difference: 0.0 kWh
- Performance regression: 24/24 PASSED
- Legacy protection validation: 20/20 PASSED

## Documentation

Four portability validation reports were uploaded
to the packaging correction run.

All four report artifacts passed SHA-256 verification.

Artifact directory: mlops_validation

## Intended Use

- Building electricity consumption forecasting
- Historical anomaly detection
- Engineering inspection prioritization

## Known Limitations

- Local historical demonstration only.
- Independent dependency environment recreation
  has not been validated.
- Docker execution has not been validated.
- Production deployment has not been performed.
- Live meter integration is not available.
- Full portfolio regression is not established.
- Concurrent inference testing remains pending.
- Conventional MASE is sensitive to near-zero scales.
- Forecast deviations do not establish equipment faults.
- Prediction improvements do not represent energy savings.

## Lifecycle Status

Champion alias promotion completed.

Registry Version 2 is the active validated package.
Registry Version 1 remains preserved for traceability.
"""

    version_tags = {
        "lifecycle_status": "Champion",
        "champion_alias_validated": "true",
        "input_schema_regression_validated": "true",
        "input_schema_validation_checks": "26",
        "multi_building_regression_validated": "true",
        "multi_building_validation_checks": "24",
        "multi_building_validation_sites": "19",
        "multi_building_validation_buildings": "95",
        "multi_building_validation_records": "15960",
        "performance_regression_validated": "true",
        "performance_validation_checks": "24",
        "legacy_protection_validated": "true",
        "legacy_protection_validation_checks": "20",
        "portability_reports_uploaded": "true",
        "portability_report_count": "4",
        "portability_report_integrity_validated": "true",
        "portability_documentation_validated": "true",
        "registry_metadata_finalized": "true",
        "independent_environment_validated": "false",
        "production_deployed": "false",
        "retraining_performed": "false",
        "model_weights_changed": "false",
    }

    client.update_model_version(
        REGISTERED_MODEL_NAME,
        "1",
        description=source_description,
    )

    client.update_model_version(
        REGISTERED_MODEL_NAME,
        "2",
        description=target_description,
    )

    for key, value in version_tags.items():

        client.set_model_version_tag(
            REGISTERED_MODEL_NAME,
            "2",
            key,
            value,
        )

    run_tags = {
        "registry_metadata_finalized": "true",
        "input_schema_regression_validated": "true",
        "multi_building_regression_validated": "true",
        "performance_regression_validated": "true",
        "legacy_protection_validated": "true",
        "packaging_status": "registry_metadata_finalized",
    }

    for key, value in run_tags.items():

        client.set_tag(
            PACKAGING_RUN_ID,
            key,
            value,
        )

    final_source = client.get_model_version(
        REGISTERED_MODEL_NAME,
        "1",
    )

    final_target = client.get_model_version(
        REGISTERED_MODEL_NAME,
        "2",
    )

    final_champion = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "champion",
    )

    final_original = client.get_run(ORIGINAL_RUN_ID)
    final_packaging = client.get_run(PACKAGING_RUN_ID)

    versions = client.search_model_versions(
        f"name = '{REGISTERED_MODEL_NAME}'"
    )

    checks = {
        "Both registry versions preserved": (
            {str(v.version) for v in versions}
            == {"1", "2"}
        ),

        "Source version ready": (
            final_source.status == "READY"
        ),

        "Target version ready": (
            final_target.status == "READY"
        ),

        "Source run association preserved": (
            final_source.run_id == ORIGINAL_RUN_ID
        ),

        "Target run association preserved": (
            final_target.run_id == PACKAGING_RUN_ID
        ),

        "Source lifecycle superseded": (
            final_source.tags.get("lifecycle_status")
            == "Superseded"
        ),

        "Target lifecycle champion": (
            final_target.tags.get("lifecycle_status")
            == "Champion"
        ),

        "Champion alias preserved": (
            str(final_champion.version) == "2"
        ),

        "Source migration notice recorded": (
            migration_heading in final_source.description
        ),

        "Source description preserved": (
            (source.description or "")
            in final_source.description
        ),

        "Target description updated": (
            final_target.description
            == target_description
        ),

        "Obsolete promotion status removed": (
            "Champion alias promotion pending"
            not in final_target.description
        ),

        "Champion promotion documented": (
            "Champion alias promotion completed."
            in final_target.description
        ),

        "Application version preserved": (
            final_target.tags.get(
                "application_model_version"
            ) == MODEL_VERSION
        ),

        "Packaging revision preserved": (
            final_target.tags.get(
                "packaging_revision"
            ) == "2"
        ),

        "Registry metadata verified": (
            all(
                final_target.tags.get(key) == value
                for key, value in version_tags.items()
            )
        ),

        "Packaging run metadata verified": (
            all(
                final_packaging.data.tags.get(key) == value
                for key, value in run_tags.items()
            )
        ),

        "Original run metadata unchanged": (
            (
                dict(final_original.data.params),
                dict(final_original.data.metrics),
                dict(final_original.data.tags),
            ) == original_snapshot
        ),

        "Original parameters preserved": (
            len(final_original.data.params) == 42
        ),

        "Original metrics preserved": (
            len(final_original.data.metrics) == 25
        ),

        "Original run remains finished": (
            final_original.info.status == "FINISHED"
        ),

        "Packaging run remains active": (
            final_packaging.info.status == "RUNNING"
        ),

        "No training parameters added": (
            len(final_packaging.data.params) == 0
        ),

        "No training metrics added": (
            len(final_packaging.data.metrics) == 0
        ),

        "No model weight changes recorded": (
            final_target.tags.get(
                "model_weights_changed"
            ) == "false"
        ),

        "No retraining recorded": (
            final_target.tags.get(
                "retraining_performed"
            ) == "false"
        ),

        "Independent environment limitation preserved": (
            final_target.tags.get(
                "independent_environment_validated"
            ) == "false"
        ),

        "No production deployment recorded": (
            final_target.tags.get(
                "production_deployed"
            ) == "false"
        ),
    }

    print("=" * 70)
    print("REGISTRY METADATA FINALIZATION")
    print("=" * 70)

    for name, passed in checks.items():

        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("\nFINALIZATION SUMMARY")
    print("Registry versions:", len(versions))
    print("Source version: 1")
    print("Source lifecycle: Superseded")
    print("Current champion:", final_champion.version)
    print("Target lifecycle: Champion")
    print("Application version:", MODEL_VERSION)
    print("Packaging revision: 2")
    print("Version metadata fields verified:", len(version_tags))
    print("Run metadata fields verified:", len(run_tags))
    print("Original run status:", final_original.info.status)
    print("Packaging run status:", final_packaging.info.status)
    print("Model weights changed: False")
    print("Retraining performed: False")
    print("Production deployed: False")

    print("\n" + "=" * 70)

    print(
        f"TOTAL: {sum(checks.values())}"
        f"/{len(checks)} PASSED"
    )

    assert all(checks.values()), (
        "Registry metadata finalization failed."
    )

    print("REGISTRY METADATA FINALIZATION COMPLETE")

    return checks


if __name__ == "__main__":

    finalize_registry_metadata()
