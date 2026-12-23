"""Promote the validated portable model to champion."""

import numpy as np

from src.forecasting import EnergyForecaster

from mlops.mlflow_config import (
    configure_mlflow,
    REGISTERED_MODEL_NAME,
    MODEL_VERSION,
)

from mlops.initialize_packaging_run import (
    ORIGINAL_RUN_ID,
)

from mlops.log_portable_model import (
    PACKAGING_RUN_ID,
)

from mlops.registry_inference import (
    RegistryForecaster,
)

from mlops.validate_model_registry import (
    prepare_registry_validation_data,
)


MODEL_ALIAS = "champion"
SOURCE_VERSION = "1"
TARGET_VERSION = "2"


def promote_portable_model():

    client = configure_mlflow()

    original_run = client.get_run(ORIGINAL_RUN_ID)
    packaging_run = client.get_run(PACKAGING_RUN_ID)

    original_version = client.get_model_version(
        REGISTERED_MODEL_NAME,
        SOURCE_VERSION,
    )

    candidate = client.get_model_version(
        REGISTERED_MODEL_NAME,
        TARGET_VERSION,
    )

    champion = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        MODEL_ALIAS,
    )

    assert original_run.info.status == "FINISHED"
    assert packaging_run.info.status == "RUNNING"

    assert original_version.status == "READY"
    assert original_version.run_id == ORIGINAL_RUN_ID

    assert candidate.status == "READY"
    assert candidate.run_id == PACKAGING_RUN_ID

    assert candidate.tags.get(
        "application_model_version"
    ) == MODEL_VERSION

    assert candidate.tags.get(
        "packaging_revision"
    ) == "2"

    required_tags = (
        "artifact_integrity_validated",
        "local_portability_validated",
        "registry_portability_validated",
        "registry_validation_passed",
    )

    for tag in required_tags:

        assert candidate.tags.get(tag) == "true", (
            f"Required validation missing: {tag}"
        )

    assert str(champion.version) in (
        SOURCE_VERSION,
        TARGET_VERSION,
    )

    assert candidate.tags.get(
        "lifecycle_status"
    ) in ("Validated Candidate", "Champion")

    inputs, targets = prepare_registry_validation_data()

    original_model = EnergyForecaster()

    expected = np.asarray(
        original_model.predict(inputs),
        dtype=np.float64,
    )

    targets = np.asarray(targets, dtype=np.float64)

    assert len(inputs) == 2208

    previous_alias_version = str(champion.version)

    print("Previous champion:", previous_alias_version)

    try:

        if previous_alias_version != TARGET_VERSION:

            client.set_registered_model_alias(
                REGISTERED_MODEL_NAME,
                MODEL_ALIAS,
                TARGET_VERSION,
            )

        promoted = client.get_model_version_by_alias(
            REGISTERED_MODEL_NAME,
            MODEL_ALIAS,
        )

        assert str(promoted.version) == TARGET_VERSION

        registry_model = RegistryForecaster(
            alias=MODEL_ALIAS
        )

        predictions = np.asarray(
            registry_model.predict(inputs),
            dtype=np.float64,
        )

        model_info = registry_model.get_model_info()

        checks = {
            "Champion alias points to version 2": (
                str(promoted.version) == TARGET_VERSION
            ),

            "Champion registry status ready": (
                promoted.status == "READY"
            ),

            "Registry inference version correct": (
                str(model_info["registry_version"])
                == TARGET_VERSION
            ),

            "Application version preserved": (
                model_info["application_version"]
                == MODEL_VERSION
            ),

            "Input feature count preserved": (
                len(registry_model.feature_order) == 47
            ),

            "Historical record count preserved": (
                len(inputs) == 2208
            ),

            "Prediction shape preserved": (
                predictions.shape == expected.shape
                == targets.shape
            ),

            "Predictions finite": (
                bool(np.isfinite(predictions).all())
            ),

            "Predictions non-negative": (
                bool((predictions >= 0).all())
            ),

            "Original predictions preserved": (
                bool(np.allclose(
                    predictions,
                    expected,
                    rtol=1e-9,
                    atol=1e-9,
                ))
            ),

            "Historical MAE preserved": (
                bool(np.isclose(
                    np.mean(np.abs(targets - predictions)),
                    np.mean(np.abs(targets - expected)),
                    rtol=1e-9,
                    atol=1e-9,
                ))
            ),

            "Historical RMSE preserved": (
                bool(np.isclose(
                    np.sqrt(np.mean(
                        (targets - predictions) ** 2
                    )),
                    np.sqrt(np.mean(
                        (targets - expected) ** 2
                    )),
                    rtol=1e-9,
                    atol=1e-9,
                ))
            ),
        }

        assert all(checks.values()), (
            "Champion inference validation failed."
        )

    except Exception:

        current = client.get_model_version_by_alias(
            REGISTERED_MODEL_NAME,
            MODEL_ALIAS,
        )

        if (
            previous_alias_version == SOURCE_VERSION
            and str(current.version) == TARGET_VERSION
        ):

            client.set_registered_model_alias(
                REGISTERED_MODEL_NAME,
                MODEL_ALIAS,
                SOURCE_VERSION,
            )

            print("Alias restored to previous version.")

        raise

    # Record lifecycle metadata after successful inference.

    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        SOURCE_VERSION,
        "lifecycle_status",
        "Superseded",
    )

    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        SOURCE_VERSION,
        "superseded_by_registry_version",
        TARGET_VERSION,
    )

    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        SOURCE_VERSION,
        "source_portability_validated",
        "false",
    )

    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        TARGET_VERSION,
        "lifecycle_status",
        "Champion",
    )

    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        TARGET_VERSION,
        "champion_alias_validated",
        "true",
    )

    run_tags = {
        "champion_alias_promoted": "true",
        "previous_champion_version": SOURCE_VERSION,
        "current_champion_version": TARGET_VERSION,
        "champion_inference_validated": "true",
        "packaging_status": "champion_promoted",
    }

    for key, value in run_tags.items():

        client.set_tag(
            PACKAGING_RUN_ID,
            key,
            value,
        )

    updated_original = client.get_model_version(
        REGISTERED_MODEL_NAME,
        SOURCE_VERSION,
    )

    updated_candidate = client.get_model_version(
        REGISTERED_MODEL_NAME,
        TARGET_VERSION,
    )

    updated_run = client.get_run(PACKAGING_RUN_ID)
    preserved_run = client.get_run(ORIGINAL_RUN_ID)

    final_champion = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        MODEL_ALIAS,
    )

    checks.update({
        "Original registry version preserved": (
            updated_original.status == "READY"
            and updated_original.run_id == ORIGINAL_RUN_ID
        ),

        "Original version marked superseded": (
            updated_original.tags.get("lifecycle_status")
            == "Superseded"
        ),

        "New version marked champion": (
            updated_candidate.tags.get("lifecycle_status")
            == "Champion"
        ),

        "Champion validation metadata preserved": (
            updated_candidate.tags.get(
                "champion_alias_validated"
            ) == "true"
        ),

        "Packaging run metadata preserved": (
            all(
                updated_run.data.tags.get(key) == value
                for key, value in run_tags.items()
            )
        ),

        "Original run remains finished": (
            preserved_run.info.status == "FINISHED"
        ),

        "Original parameters preserved": (
            preserved_run.data.params
            == original_run.data.params
            and len(preserved_run.data.params) == 42
        ),

        "Original metrics preserved": (
            preserved_run.data.metrics
            == original_run.data.metrics
            and len(preserved_run.data.metrics) == 25
        ),

        "Both registry versions preserved": (
            len(client.search_model_versions(
                f"name = '{REGISTERED_MODEL_NAME}'"
            )) == 2
        ),

        "Final champion version correct": (
            str(final_champion.version) == TARGET_VERSION
        ),

        "Packaging run remains active": (
            updated_run.info.status == "RUNNING"
        ),

        "No retraining performed": (
            updated_candidate.tags.get(
                "retraining_performed"
            ) == "false"
        ),

        "Production deployment not claimed": (
            updated_candidate.tags.get(
                "production_deployed"
            ) == "false"
        ),
    })

    print("\n" + "=" * 65)
    print("CHAMPION ALIAS PROMOTION VALIDATION")
    print("=" * 65)

    for name, passed in checks.items():

        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("\nPROMOTION SUMMARY")
    print("Registered model:", REGISTERED_MODEL_NAME)
    print("Previous champion: 1")
    print("Current champion:", final_champion.version)
    print("Application version:", MODEL_VERSION)
    print("Packaging revision: 2")
    print("Registry status:", final_champion.status)
    print("Historical records:", len(inputs))

    print(
        "Maximum prediction difference:",
        np.max(np.abs(predictions - expected)),
    )

    print("Original version preserved: True")
    print("Retraining performed: False")
    print("Production deployed: False")

    print("\n" + "=" * 65)

    print(
        f"TOTAL: {sum(checks.values())}"
        f"/{len(checks)} PASSED"
    )

    assert all(checks.values()), (
        "Final promotion validation failed."
    )

    print("CHAMPION ALIAS PROMOTION COMPLETE")

    return checks


if __name__ == "__main__":

    promote_portable_model()
