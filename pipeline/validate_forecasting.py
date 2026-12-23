"""Multi-building regression validation for pipeline forecasting."""

from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

from pipeline.config import (
    PROJECT_ROOT,
    MODEL_ALIAS,
    RISK_INVENTORY_PATH,
    FORECAST_OUTPUT_COLUMNS,
)

from pipeline.contracts import PipelineRequest
from pipeline.data_loader import load_historical_data
from pipeline.data_quality import assess_data_quality

from pipeline.forecasting import (
    initialize_forecaster,
    generate_forecasts,
)

from pipeline.forecast_output import (
    build_forecast_output,
    calculate_forecast_metrics,
)

from pipeline.validate_inputs import (
    select_validation_buildings,
)

from src.forecasting import EnergyForecaster


START_DATE = date(2017, 10, 1)
END_DATE = date(2017, 10, 7)

REPORT_DIR = PROJECT_ROOT / "reports" / "mlops"


def validate_forecasting():
    """Validate forecasting equivalence across historical buildings."""

    started = perf_counter()

    model = initialize_forecaster()

    original_model = EnergyForecaster()

    inventory = pd.read_parquet(
        RISK_INVENTORY_PATH,
        columns=[
            "site_id",
            "building_id",
            "primaryspaceusage",
        ],
    )

    sample = select_validation_buildings(inventory)

    results = []

    print("=" * 70)
    print("PIPELINE FORECASTING REGRESSION")
    print("=" * 70)

    for index, row in enumerate(
        sample.itertuples(index=False),
        start=1,
    ):

        request = PipelineRequest(
            site_id=row.site_id,
            building_id=row.building_id,
            start_date=START_DATE,
            end_date=END_DATE,
        )

        data = load_historical_data(
            request,
            model.feature_order,
        )

        quality_data, quality_summary = (
            assess_data_quality(data, request)
        )

        original_input = quality_data.copy(deep=True)

        (
            predictions,
            model_metadata,
            feature_summary,
            forecast_summary,
        ) = generate_forecasts(
            quality_data,
            model,
        )

        registry_predictions = model.predict(
            quality_data
        )

        original_predictions = original_model.predict(
            quality_data
        )

        output = build_forecast_output(
            quality_data,
            predictions,
        )

        metrics = calculate_forecast_metrics(output)

        evaluated = output.loc[
            output["actual_available"]
        ]

        unavailable = output.loc[
            ~output["actual_available"]
        ]

        residuals = evaluated[
            "residual_kwh"
        ].to_numpy(dtype="float64")

        registry_difference = float(
            np.max(
                np.abs(
                    predictions - registry_predictions
                )
            )
        )

        original_difference = float(
            np.max(
                np.abs(
                    predictions - original_predictions
                )
            )
        )

        record = {
            "site_id": row.site_id,

            "building_id": row.building_id,

            "primaryspaceusage": row.primaryspaceusage,

            "registry_version": model.registry_version,

            "input_records": len(data),

            "forecast_records": len(output),

            "evaluated_records": metrics[
                "evaluated_records"
            ],

            "unevaluated_records": metrics[
                "unevaluated_records"
            ],

            "evaluation_available": metrics[
                "evaluation_available"
            ],

            "evaluation_coverage_pct": metrics[
                "evaluation_coverage_pct"
            ],

            "missing_feature_values": feature_summary[
                "missing_feature_values"
            ],

            "records_with_missing_features": feature_summary[
                "records_with_missing_features"
            ],

            "mae_kwh": metrics["mae_kwh"],

            "rmse_kwh": metrics["rmse_kwh"],

            "mean_residual_kwh": metrics[
                "mean_residual_kwh"
            ],

            "total_absolute_residual_kwh": float(
                np.abs(residuals).sum()
            ),

            "sum_squared_residuals": float(
                np.square(residuals).sum()
            ),

            "total_residual_kwh": float(
                residuals.sum()
            ),

            "total_predicted_kwh": metrics[
                "total_predicted_kwh"
            ],

            "evaluated_actual_kwh": metrics[
                "evaluated_actual_kwh"
            ],

            "evaluated_predicted_kwh": metrics[
                "evaluated_predicted_kwh"
            ],

            "maximum_registry_difference": (
                registry_difference
            ),

            "maximum_original_difference": (
                original_difference
            ),

            "registry_equivalent": bool(
                np.allclose(
                    predictions,
                    registry_predictions,
                    rtol=1e-9,
                    atol=1e-9,
                )
            ),

            "original_model_equivalent": bool(
                np.allclose(
                    predictions,
                    original_predictions,
                    rtol=1e-9,
                    atol=1e-9,
                )
            ),

            "output_schema_valid": (
                list(output.columns)
                == list(FORECAST_OUTPUT_COLUMNS)
            ),

            "timestamps_preserved": (
                output["timestamp"].equals(
                    quality_data["timestamp"]
                )
            ),

            "index_preserved": (
                output.index.equals(
                    quality_data.index
                )
            ),

            "input_preserved": (
                quality_data.equals(original_input)
            ),

            "predictions_finite": bool(
                np.isfinite(predictions).all()
            ),

            "predictions_nonnegative": bool(
                (predictions >= 0).all()
            ),

            "residuals_valid": bool(
                np.allclose(
                    evaluated["residual_kwh"],
                    evaluated["actual_kwh"]
                    - evaluated["predicted_kwh"],
                )
            ),

            "absolute_residuals_valid": bool(
                np.allclose(
                    evaluated["absolute_residual_kwh"],
                    evaluated["residual_kwh"].abs(),
                )
            ),

            "unavailable_actuals_masked": bool(
                unavailable["actual_kwh"].isna().all()
            ),

            "unavailable_residuals_masked": bool(
                unavailable[
                    [
                        "residual_kwh",
                        "absolute_residual_kwh",
                    ]
                ].isna().all().all()
            ),

            "unavailable_forecasts_preserved": bool(
                np.isfinite(
                    unavailable["predicted_kwh"]
                ).all()
            ),

            "actual_accounting_valid": (
                metrics["evaluated_records"]
                == quality_summary["valid_actual_records"]
                and metrics["unevaluated_records"]
                == quality_summary["excluded_actual_records"]
            ),

            "records_dropped": forecast_summary[
                "records_dropped"
            ],

            "retraining_performed": forecast_summary[
                "retraining_performed"
            ],
        }

        results.append(record)

        print(
            f"[{index:02d}/{len(sample)}] "
            f"{row.building_id} | "
            f"Forecasts: {len(output)} | "
            f"Evaluated: {len(evaluated)} | "
            f"Equivalent: "
            f"{record['original_model_equivalent']}"
        )

    report = pd.DataFrame(results)

    evaluated_count = int(
        report["evaluated_records"].sum()
    )

    assert evaluated_count > 0, (
        "No eligible actual records available."
    )

    overall_mae = (
        report["total_absolute_residual_kwh"].sum()
        / evaluated_count
    )

    overall_rmse = np.sqrt(
        report["sum_squared_residuals"].sum()
        / evaluated_count
    )

    overall_bias = (
        report["total_residual_kwh"].sum()
        / evaluated_count
    )

    evaluated_buildings = report.loc[
        report["evaluation_available"]
    ]

    checks = {
        "Registry version correct": (
            model.registry_version == "2"
        ),

        "Sample building count correct": (
            len(report) == 95
        ),

        "All sites represented": (
            report["site_id"].nunique() == 19
        ),

        "Five buildings per site": (
            report.groupby("site_id")
            .size().eq(5).all()
        ),

        "Sample buildings unique": (
            report["building_id"].is_unique
        ),

        "Usage categories preserved": (
            report["primaryspaceusage"].nunique() == 14
        ),

        "Input record count correct": (
            report["input_records"].sum() == 15960
        ),

        "Forecast record count correct": (
            report["forecast_records"].sum() == 15960
        ),

        "Per-building record counts preserved": (
            report["input_records"]
            .eq(report["forecast_records"]).all()
        ),

        "Evaluated actual count correct": (
            evaluated_count == 15424
        ),

        "Unevaluated actual count correct": (
            report["unevaluated_records"].sum() == 536
        ),

        "Actual record accounting consistent": (
            report["actual_accounting_valid"].all()
        ),

        "Forecast record accounting consistent": (
            (
                report["evaluated_records"]
                + report["unevaluated_records"]
            ).eq(report["forecast_records"]).all()
        ),

        "Registry predictions equivalent": (
            report["registry_equivalent"].all()
        ),

        "Original model predictions equivalent": (
            report["original_model_equivalent"].all()
        ),

        "All forecast outputs valid": (
            report["output_schema_valid"].all()
        ),

        "Timestamps preserved": (
            report["timestamps_preserved"].all()
        ),

        "Record indices preserved": (
            report["index_preserved"].all()
        ),

        "Original inputs unchanged": (
            report["input_preserved"].all()
        ),

        "All predictions finite": (
            report["predictions_finite"].all()
        ),

        "All predictions non-negative": (
            report["predictions_nonnegative"].all()
        ),

        "Residual calculations correct": (
            report["residuals_valid"].all()
        ),

        "Absolute residual calculations correct": (
            report["absolute_residuals_valid"].all()
        ),

        "Unavailable actuals masked": (
            report["unavailable_actuals_masked"].all()
        ),

        "Unavailable residuals masked": (
            report["unavailable_residuals_masked"].all()
        ),

        "Unavailable forecasts preserved": (
            report["unavailable_forecasts_preserved"].all()
        ),

        "Missing feature records preserved": (
            report["records_with_missing_features"].sum()
            == 799
        ),

        "No records dropped": (
            report["records_dropped"].eq(0).all()
        ),

        "Building evaluation metrics finite": (
            np.isfinite(
                evaluated_buildings[
                    [
                        "mae_kwh",
                        "rmse_kwh",
                        "mean_residual_kwh",
                    ]
                ].to_numpy(dtype="float64")
            ).all()
        ),

        "Overall evaluation metrics valid": (
            np.isfinite(
                [
                    overall_mae,
                    overall_rmse,
                    overall_bias,
                ]
            ).all()
            and overall_mae >= 0
            and overall_rmse >= overall_mae - 1e-9
        ),

        "Evaluation coverage within bounds": (
            report["evaluation_coverage_pct"]
            .between(0, 100).all()
        ),

        "Registry version consistent": (
            report["registry_version"]
            .eq(model.registry_version).all()
        ),

        "No retraining performed": (
            not report["retraining_performed"].any()
        ),

        "Champion alias unchanged": (
            str(
                model.client.get_model_version_by_alias(
                    model.get_model_info()["registered_model"],
                    MODEL_ALIAS,
                ).version
            ) == model.registry_version
        ),
    }

    print("\n" + "=" * 70)
    print("REGRESSION VALIDATION")
    print("=" * 70)

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    assert all(checks.values()), (
        "Pipeline forecasting regression failed."
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = (
        REPORT_DIR
        / (
            "pipeline_forecasting_validation_"
            f"v{model.registry_version}.csv"
        )
    )

    report.to_csv(
        report_path,
        index=False,
    )

    elapsed = perf_counter() - started

    print("\nREGRESSION SUMMARY")

    print("Registry version:", model.registry_version)
    print("Sample buildings:", len(report))
    print("Sample sites:", report["site_id"].nunique())
    print("Usage types:", report["primaryspaceusage"].nunique())
    print("Input records:", report["input_records"].sum())
    print("Forecast records:", report["forecast_records"].sum())
    print("Evaluated records:", evaluated_count)

    print(
        "Unevaluated records:",
        report["unevaluated_records"].sum()
    )

    print(
        "Evaluation coverage:",
        f"{evaluated_count / report['forecast_records'].sum() * 100:.4f}%"
    )

    print(
        "Buildings with evaluation:",
        len(evaluated_buildings)
    )

    print(
        "Records with missing features:",
        report["records_with_missing_features"].sum()
    )

    print(
        "Registry-equivalent buildings:",
        report["registry_equivalent"].sum()
    )

    print(
        "Original-model-equivalent buildings:",
        report["original_model_equivalent"].sum()
    )

    print(
        "Maximum registry prediction difference:",
        f"{report['maximum_registry_difference'].max():.12f}"
    )

    print(
        "Maximum original prediction difference:",
        f"{report['maximum_original_difference'].max():.12f}"
    )

    print(f"Overall MAE: {overall_mae:.6f} kWh")
    print(f"Overall RMSE: {overall_rmse:.6f} kWh")
    print(f"Overall mean residual: {overall_bias:.6f} kWh")

    print(
        "Records dropped:",
        report["records_dropped"].sum()
    )

    print(f"Execution time: {elapsed:.2f} seconds")

    print(
        "Report:",
        report_path.relative_to(PROJECT_ROOT)
    )

    print("\n" + "=" * 70)

    print(
        f"TOTAL: {sum(checks.values())}/"
        f"{len(checks)} PASSED"
    )

    print("PIPELINE FORECASTING REGRESSION COMPLETE")

    return report


if __name__ == "__main__":
    validate_forecasting()
