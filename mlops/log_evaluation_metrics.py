"""Log historical forecasting evaluation metrics to MLflow."""

import json
import math

import pandas as pd

from mlflow.entities import Metric

from mlops.initialize_run import initialize_run

from mlops.mlflow_config import (
    MODEL_NAME,
    REPORTS_DIR,
    configure_mlflow,
)


def collect_evaluation_metrics():
    """Collect and cross-check historical evaluation results."""

    metadata = json.loads(
        (REPORTS_DIR / "evaluation_metadata.json").read_text()
    )

    performance = pd.read_csv(
        REPORTS_DIR / "model_performance_summary.csv"
    )

    selection = pd.read_csv(
        REPORTS_DIR / "final_model_selection.csv"
    )

    expected_models = {
        "LightGBM_Optimized",
        "LightGBM_Initial",
        "Seasonal_Naive_24h",
        "Seasonal_Naive_168h",
    }

    if set(performance["model"]) != expected_models:
        raise ValueError("Unexpected evaluation models.")

    if performance["model"].duplicated().any():
        raise ValueError("Duplicate model evaluation records.")

    selected = performance.loc[
        performance["model"] == MODEL_NAME
    ].iloc[0]

    if len(selection) != 1:
        raise ValueError("Invalid model selection report.")

    if selection.iloc[0]["selected_model"] != MODEL_NAME:
        raise ValueError("Selected model mismatch.")

    if metadata["selected_model"] != MODEL_NAME:
        raise ValueError("Evaluation metadata mismatch.")

    metric_columns = {
        "MAE": "mae_kwh",
        "RMSE": "rmse_kwh",
        "MASE": "conventional_mase",
        "median_building_MASE": "median_building_mase",
        "buildings_below_1_pct": "buildings_below_mase_1_pct",
    }

    metrics = {}

    for source, destination in metric_columns.items():

        value = float(selected[source])

        metadata_value = float(
            metadata["test_metrics"][source]
        )

        if not math.isclose(
            value,
            metadata_value,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                f"Evaluation metric mismatch: {source}"
            )

        metrics[f"test_{destination}"] = value

    evaluation_records = int(
        metadata["test_evaluation_records"]
    )

    if not performance["evaluation_records"].eq(
        evaluation_records
    ).all():
        raise ValueError("Common evaluation record mismatch.")

    metrics.update({
        "test_evaluation_records": evaluation_records,
        "test_mase_records": int(selected["mase_records"]),
        "test_mase_coverage_pct": float(
            selected["mase_coverage_pct"]
        ),
        "mae_improvement_vs_24h_pct": float(
            metadata["baseline_improvement"]["MAE_pct"]
        ),
        "rmse_improvement_vs_24h_pct": float(
            metadata["baseline_improvement"]["RMSE_pct"]
        ),
    })

    for _, row in performance.iterrows():

        if row["model"] == MODEL_NAME:
            continue

        prefix = f"reference_{row['model'].lower()}"

        for source, destination in metric_columns.items():
            metrics[f"{prefix}_{destination}"] = float(
                row[source]
            )

    for key, value in metrics.items():
        if not math.isfinite(value):
            raise ValueError(f"Non-finite metric: {key}")

        if value < 0:
            raise ValueError(f"Negative metric: {key}")

    return metrics


def log_evaluation_metrics():
    """Log historical metrics without duplicate entries."""

    client = configure_mlflow()
    run = initialize_run()

    run_id = run.info.run_id
    metrics = collect_evaluation_metrics()

    existing = client.get_run(run_id).data.metrics

    for key, value in metrics.items():
        if key in existing and not math.isclose(
            existing[key],
            value,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                f"Existing metric mismatch: {key}"
            )

    missing = [
        Metric(
            key=key,
            value=float(value),
            timestamp=run.info.start_time,
            step=0,
        )
        for key, value in metrics.items()
        if key not in existing
    ]

    if missing:
        client.log_batch(
            run_id=run_id,
            metrics=missing,
        )

    stored = client.get_run(run_id).data.metrics

    for key, value in metrics.items():
        if key not in stored or not math.isclose(
            stored[key],
            value,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise RuntimeError(
                f"Metric logging failed: {key}"
            )

    client.set_tag(
        run_id,
        "metrics_logged",
        "true",
    )

    client.set_tag(
        run_id,
        "evaluation_scope",
        "Historical Common Test Observations",
    )

    client.set_tag(
        run_id,
        "mase_limitation",
        "Conventional MASE sensitive to near-zero scales",
    )

    return run_id, metrics


if __name__ == "__main__":

    run_id, metrics = log_evaluation_metrics()

    print("\nMODEL METRIC LOGGING")
    print(f"Run ID: {run_id}")
    print(f"Logged metrics: {len(metrics)}")

    for key, value in sorted(metrics.items()):
        print(f"{key}: {value:.6f}")

    print("\nMODEL METRIC LOGGING COMPLETE")
