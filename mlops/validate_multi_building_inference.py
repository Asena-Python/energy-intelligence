"""Validate registry inference across multiple sites and buildings."""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.forecasting import EnergyForecaster

from mlops.registry_inference import RegistryForecaster

from mlops.mlflow_config import (
    PROJECT_ROOT,
    configure_mlflow,
    REGISTERED_MODEL_NAME,
)


MAX_BUILDINGS_PER_SITE = 5
MAX_RECORDS_PER_BUILDING = 168

TEST_START = pd.Timestamp("2017-10-01")
TEST_END = pd.Timestamp("2018-01-01")


def validate_multi_building_inference():
    """Compare original and registered models across the portfolio."""

    original = EnergyForecaster()
    client = configure_mlflow()

    expected_registry_version = str(
        client.get_model_version_by_alias(
            REGISTERED_MODEL_NAME,
            "champion",
        ).version
    )

    registry = RegistryForecaster()

    assert str(registry.registry_version) == (
        expected_registry_version
    )

    feature_order = registry.feature_order

    source_dir = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "engineered_features"
    )

    files = sorted(source_dir.glob("*.parquet"))

    if len(files) != 19:
        raise RuntimeError(
            f"Expected 19 site files, found {len(files)}."
        )

    columns = list(dict.fromkeys([
        "timestamp",
        "electricity_kwh",
        "electricity_imputed_flag",
        *feature_order,
    ]))

    results = []
    samples = []

    print("\nMULTI-BUILDING INFERENCE VALIDATION")
    print("=" * 65)

    for path in files:

        table = pq.read_table(
            path,
            columns=columns,
            filters=[
                ("timestamp", ">=", TEST_START),
                ("timestamp", "<", TEST_END),
            ],
        )

        data = table.to_pandas()

        del table

        target = pd.to_numeric(
            data["electricity_kwh"],
            errors="raise",
        )

        valid = (
            target.notna()
            & np.isfinite(target)
            & (target >= 0)
            & data["electricity_imputed_flag"].eq(False)
        )

        data = data.loc[valid]

        if data.empty:
            raise RuntimeError(
                f"No valid test records for {path.stem}."
            )

        inventory = (
            data[
                ["building_id", "primaryspaceusage"]
            ]
            .drop_duplicates(subset="building_id")
            .sort_values("building_id")
        )

        diverse = inventory.drop_duplicates(
            subset="primaryspaceusage"
        )

        remaining = inventory.loc[
            ~inventory["building_id"].isin(
                diverse["building_id"]
            )
        ]

        selected = (
            pd.concat([diverse, remaining])
            .head(MAX_BUILDINGS_PER_SITE)
            ["building_id"]
            .tolist()
        )

        sample = (
            data.loc[
                data["building_id"].isin(selected)
            ]
            .sort_values(["building_id", "timestamp"])
            .groupby(
                "building_id",
                observed=True,
                sort=False,
            )
            .head(MAX_RECORDS_PER_BUILDING)
            .copy()
            .reset_index(drop=True)
        )

        if sample.duplicated(
            ["building_id", "timestamp"]
        ).any():
            raise RuntimeError(
                f"Duplicate records in {path.stem}."
            )

        inputs = sample[feature_order]

        expected = np.asarray(
            original.predict(inputs),
            dtype=np.float64,
        )

        predicted = registry.predict(inputs)

        difference = float(
            np.max(np.abs(expected - predicted))
        )

        actual = sample[
            "electricity_kwh"
        ].to_numpy(dtype=np.float64)

        original_mae = float(
            np.mean(np.abs(actual - expected))
        )

        registry_mae = float(
            np.mean(np.abs(actual - predicted))
        )

        result = {
            "site_id": path.stem,
            "buildings": int(
                sample["building_id"].nunique()
            ),
            "building_types": int(
                sample["primaryspaceusage"].nunique()
            ),
            "records": len(sample),
            "original_mae_kwh": original_mae,
            "registry_mae_kwh": registry_mae,
            "max_prediction_difference": difference,
            "predictions_match": bool(
                np.allclose(
                    expected,
                    predicted,
                    rtol=1e-9,
                    atol=1e-9,
                )
            ),
            "predictions_finite": bool(
                np.isfinite(predicted).all()
            ),
            "predictions_non_negative": bool(
                (predicted >= 0).all()
            ),
            "prediction_count_correct": (
                len(predicted) == len(sample)
            ),
        }

        results.append(result)
        samples.append(sample)

        print(
            f"{'PASS' if result['predictions_match'] else 'FAIL'}"
            f" | {path.stem:<12}"
            f" | Buildings: {result['buildings']}"
            f" | Records: {len(sample):>4}"
            f" | Difference: {difference:.12f}"
        )

        del data, sample, inputs

    summary = pd.DataFrame(results)

    portfolio = pd.concat(
        samples,
        ignore_index=True,
    )

    portfolio_inputs = portfolio[feature_order]

    original_predictions = np.asarray(
        original.predict(portfolio_inputs),
        dtype=np.float64,
    )

    registry_predictions = registry.predict(
        portfolio_inputs
    )

    actual = portfolio[
        "electricity_kwh"
    ].to_numpy(dtype=np.float64)

    original_mae = float(
        np.mean(
            np.abs(actual - original_predictions)
        )
    )

    registry_mae = float(
        np.mean(
            np.abs(actual - registry_predictions)
        )
    )

    original_rmse = float(
        np.sqrt(
            np.mean(
                (actual - original_predictions) ** 2
            )
        )
    )

    registry_rmse = float(
        np.sqrt(
            np.mean(
                (actual - registry_predictions) ** 2
            )
        )
    )

    checks = {
        "All 19 site files available": (
            len(files) == 19
        ),

        "All 19 sites evaluated": (
            summary["site_id"].nunique() == 19
        ),

        "Multiple buildings evaluated": (
            portfolio["building_id"].nunique() > 19
        ),

        "Multiple building types evaluated": (
            portfolio["primaryspaceusage"].nunique() > 1
        ),

        "Every site contains valid observations": (
            (summary["records"] > 0).all()
        ),

        "Building sampling limit respected": (
            (
                summary["buildings"]
                <= MAX_BUILDINGS_PER_SITE
            ).all()
        ),

        "Record sampling limit respected": (
            portfolio.groupby(
                "building_id",
                observed=True,
            ).size().max()
            <= MAX_RECORDS_PER_BUILDING
        ),

        "Site record counts consistent": (
            summary["records"].sum()
            == len(portfolio)
        ),

        "No duplicate building timestamps": (
            not portfolio.duplicated(
                ["building_id", "timestamp"]
            ).any()
        ),

        "Chronological test period preserved": (
            (
                (portfolio["timestamp"] >= TEST_START)
                & (portfolio["timestamp"] < TEST_END)
            ).all()
        ),

        "Valid observed targets preserved": (
            np.isfinite(actual).all()
            and (actual >= 0).all()
            and portfolio[
                "electricity_imputed_flag"
            ].eq(False).all()
        ),

        "Input feature count correct": (
            portfolio_inputs.shape[1] == 47
        ),

        "All site predictions match": (
            summary["predictions_match"].all()
        ),

        "All site predictions finite": (
            summary["predictions_finite"].all()
        ),

        "All site predictions non-negative": (
            summary["predictions_non_negative"].all()
        ),

        "All site prediction counts correct": (
            summary["prediction_count_correct"].all()
        ),

        "Portfolio prediction shape correct": (
            registry_predictions.shape
            == (len(portfolio),)
        ),

        "Portfolio predictions finite": (
            np.isfinite(registry_predictions).all()
        ),

        "Portfolio predictions non-negative": (
            (registry_predictions >= 0).all()
        ),

        "Portfolio predictions match": (
            np.allclose(
                original_predictions,
                registry_predictions,
                rtol=1e-9,
                atol=1e-9,
            )
        ),

        "Portfolio MAE preserved": (
            np.isclose(
                original_mae,
                registry_mae,
                rtol=1e-9,
                atol=1e-9,
            )
        ),

        "Portfolio RMSE preserved": (
            np.isclose(
                original_rmse,
                registry_rmse,
                rtol=1e-9,
                atol=1e-9,
            )
        ),

        "Registry version preserved": (
            str(registry.registry_version)
            == expected_registry_version
            and str(
                client.get_model_version_by_alias(
                    REGISTERED_MODEL_NAME,
                    "champion",
                ).version
            ) == expected_registry_version
        ),

        "Application version preserved": (
            registry.application_version == "1.0.0"
        ),
    }

    print("\n" + "=" * 65)
    print("VALIDATION CHECKS")
    print("=" * 65)

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("\nMULTI-BUILDING VALIDATION SUMMARY")
    print("Registry version:", expected_registry_version)
    print(f"Sites: {summary['site_id'].nunique()}")
    print(f"Buildings: {portfolio['building_id'].nunique()}")
    print(
        f"Building types: "
        f"{portfolio['primaryspaceusage'].nunique()}"
    )
    print(f"Test records: {len(portfolio):,}")
    print(f"Input features: {portfolio_inputs.shape[1]}")

    print("\nSAMPLED PORTFOLIO PERFORMANCE")

    print(
        f"Original MAE: {original_mae:.6f} kWh"
    )

    print(
        f"Registry MAE: {registry_mae:.6f} kWh"
    )

    print(
        f"Original RMSE: {original_rmse:.6f} kWh"
    )

    print(
        f"Registry RMSE: {registry_rmse:.6f} kWh"
    )

    print(
        "Maximum prediction difference: "
        f"{np.max(np.abs(original_predictions - registry_predictions)):.12f}"
    )

    print("\n" + "=" * 65)
    print(f"TOTAL: {sum(checks.values())}/{len(checks)} PASSED")

    assert all(checks.values()), (
        "Multi-building inference validation failed."
    )

    report_dir = PROJECT_ROOT / "reports" / "mlops"
    report_dir.mkdir(parents=True, exist_ok=True)

    report_path = (
        report_dir
        / (
            "multi_building_inference_validation_"
            f"v{expected_registry_version}.csv"
        )
    )

    summary.to_csv(report_path, index=False)

    print(f"\nReport saved: {report_path}")

    print("MULTI-BUILDING INFERENCE VALIDATION COMPLETE")

    return checks


if __name__ == "__main__":
    validate_multi_building_inference()
