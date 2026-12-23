"""Validate integrated MLflow parameters and evaluation metrics."""

import math

from mlops.mlflow_config import configure_mlflow
from mlops.initialize_run import initialize_run
from mlops.log_model_parameters import collect_model_parameters
from mlops.log_evaluation_metrics import collect_evaluation_metrics


def validate_tracking_data():

    client = configure_mlflow()
    run = initialize_run()

    run_id = run.info.run_id

    params = run.data.params
    metrics = run.data.metrics
    tags = run.data.tags

    expected_params = collect_model_parameters()
    expected_metrics = collect_evaluation_metrics()

    def close(first, second):
        return math.isclose(
            float(first),
            float(second),
            rel_tol=1e-9,
            abs_tol=1e-9,
        )

    mae_improvement = (
        1 - metrics["test_mae_kwh"]
        / metrics["reference_seasonal_naive_24h_mae_kwh"]
    ) * 100

    rmse_improvement = (
        1 - metrics["test_rmse_kwh"]
        / metrics["reference_seasonal_naive_24h_rmse_kwh"]
    ) * 100

    mase_coverage = (
        metrics["test_mase_records"]
        / metrics["test_evaluation_records"]
    ) * 100

    checks = {
        "Run ID available": bool(run_id),

        "Exact parameter count": len(params) == 42,

        "Exact metric count": len(metrics) == 25,

        "Parameter schema consistent": (
            set(params) == set(expected_params)
        ),

        "Metric schema consistent": (
            set(metrics) == set(expected_metrics)
        ),

        "All parameter values verified": (
            params == expected_params
        ),

        "All metric values verified": all(
            key in metrics and close(metrics[key], value)
            for key, value in expected_metrics.items()
        ),

        "Evaluation record counts consistent": close(
            params["test_evaluation_records"],
            metrics["test_evaluation_records"],
        ),

        "MAE improvement independently verified": close(
            mae_improvement,
            metrics["mae_improvement_vs_24h_pct"],
        ),

        "RMSE improvement independently verified": close(
            rmse_improvement,
            metrics["rmse_improvement_vs_24h_pct"],
        ),

        "MASE coverage independently verified": close(
            mase_coverage,
            metrics["test_mase_coverage_pct"],
        ),

        "Optimized model improves initial MAE": (
            metrics["test_mae_kwh"]
            < metrics["reference_lightgbm_initial_mae_kwh"]
        ),

        "Optimized model improves initial RMSE": (
            metrics["test_rmse_kwh"]
            < metrics["reference_lightgbm_initial_rmse_kwh"]
        ),

        "Median building MASE below one": (
            metrics["test_median_building_mase"] < 1
        ),

        "Conventional MASE retained": (
            "test_conventional_mase" in metrics
        ),

        "MASE limitation documented": bool(
            tags.get("mase_limitation")
        ),

        "No duplicate metric history": all(
            len(client.get_metric_history(run_id, key)) == 1
            for key in expected_metrics
        ),

        "Parameter logging completed": (
            tags.get("parameters_logged") == "true"
        ),

        "Metric logging completed": (
            tags.get("metrics_logged") == "true"
        ),

        "Retrospective import preserved": (
            tags.get("run_type") == "Retrospective Model Import"
        ),

        "No retraining performed": (
            tags.get("retraining_performed") == "false"
        ),
    }

    print("=" * 65)
    print("INTEGRATED MLFLOW TRACKING DATA VALIDATION")
    print("=" * 65)

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("\nVERIFIED PERFORMANCE SUMMARY")
    print(f"Run ID: {run_id}")
    print(f"Parameters: {len(params)}")
    print(f"Metrics: {len(metrics)}")
    print(f"Test MAE: {metrics['test_mae_kwh']:.6f} kWh")
    print(f"Test RMSE: {metrics['test_rmse_kwh']:.6f} kWh")
    print(f"MAE improvement: {mae_improvement:.4f}%")
    print(f"RMSE improvement: {rmse_improvement:.4f}%")
    print(f"MASE coverage: {mase_coverage:.4f}%")

    print("\n" + "=" * 65)
    print(f"TOTAL: {sum(checks.values())}/{len(checks)} PASSED")

    assert all(checks.values()), (
        "Integrated tracking data validation failed."
    )

    client.set_tag(
        run_id,
        "tracking_data_validated",
        "true",
    )

    print("MLFLOW TRACKING DATA VALIDATION COMPLETE")

    return checks


if __name__ == "__main__":
    validate_tracking_data()
