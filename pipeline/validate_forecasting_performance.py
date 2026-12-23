"""Benchmark historical forecasting pipeline performance."""

from datetime import date, timedelta
from time import perf_counter
from threading import Thread, Event

import numpy as np
import pandas as pd
import psutil

from pipeline.config import (
    PROJECT_ROOT,
    MODEL_ALIAS,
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


REPORT_DIR = PROJECT_ROOT / "reports" / "mlops"

START_DATE = date(2017, 10, 1)

SCENARIOS = [
    ("1 Day", 1),
    ("7 Days", 7),
    ("30 Days", 30),
    ("60 Days", 60),
    ("Full Test Period", 92),
]

REPEATS = 5

PROCESS = psutil.Process()


def memory_mib():
    """Return current process resident memory."""

    return PROCESS.memory_info().rss / (1024 ** 2)


class MemoryMonitor:
    """Sample process memory during pipeline execution."""

    def __init__(self):

        self.stop_event = Event()

        self.baseline_mib = memory_mib()

        self.peak_mib = self.baseline_mib

        self.thread = Thread(
            target=self.sample,
            daemon=True,
        )

    def sample(self):

        while not self.stop_event.is_set():

            self.peak_mib = max(
                self.peak_mib,
                memory_mib(),
            )

            self.stop_event.wait(0.01)

    def __enter__(self):

        self.thread.start()

        return self

    def __exit__(self, exc_type, exc_value, traceback):

        self.stop_event.set()

        self.thread.join()

        self.peak_mib = max(
            self.peak_mib,
            memory_mib(),
        )


def execute_forecasting(request, model):
    """Execute the forecasting workflow and measure each stage."""

    with MemoryMonitor() as monitor:

        started = perf_counter()

        data = load_historical_data(
            request,
            model.feature_order,
        )

        loaded_at = perf_counter()

        quality_data, quality_summary = (
            assess_data_quality(data, request)
        )

        quality_at = perf_counter()

        (
            predictions,
            model_metadata,
            feature_summary,
            forecast_summary,
        ) = generate_forecasts(
            quality_data,
            model,
        )

        forecast_at = perf_counter()

        output = build_forecast_output(
            quality_data,
            predictions,
        )

        metrics = calculate_forecast_metrics(
            output
        )

        finished = perf_counter()

    total_seconds = finished - started

    result = {
        "records": len(output),

        "evaluated_records": metrics[
            "evaluated_records"
        ],

        "unevaluated_records": metrics[
            "unevaluated_records"
        ],

        "data_loading_ms": (
            (loaded_at - started) * 1000
        ),

        "data_quality_ms": (
            (quality_at - loaded_at) * 1000
        ),

        "feature_and_forecasting_ms": (
            (forecast_at - quality_at) * 1000
        ),

        "output_and_metrics_ms": (
            (finished - forecast_at) * 1000
        ),

        "total_execution_ms": (
            total_seconds * 1000
        ),

        "throughput_records_per_second": (
            len(output) / total_seconds
        ),

        "baseline_memory_mib": (
            monitor.baseline_mib
        ),

        "peak_memory_mib": (
            monitor.peak_mib
        ),

        "additional_peak_memory_mib": (
            monitor.peak_mib - monitor.baseline_mib
        ),

        "predictions_finite": bool(
            np.isfinite(predictions).all()
        ),

        "predictions_nonnegative": bool(
            (predictions >= 0).all()
        ),

        "records_dropped": (
            forecast_summary["records_dropped"]
        ),
    }

    return result, predictions


def validate_forecasting_performance():
    """Benchmark repeated forecasting pipeline requests."""

    print("=" * 70)
    print("PIPELINE FORECASTING PERFORMANCE VALIDATION")
    print("=" * 70)

    loading_started = perf_counter()

    model = initialize_forecaster()

    model_loading_seconds = (
        perf_counter() - loading_started
    )

    print("Registry version:", model.registry_version)

    print(
        "Model loading time:",
        f"{model_loading_seconds:.4f} seconds"
    )

    # Warm-up execution excluded from measurements.

    warmup_request = PipelineRequest(
        site_id="Lamb",
        building_id="Lamb_assembly_Tasha",
        start_date=START_DATE,
        end_date=START_DATE,
    )

    execute_forecasting(
        warmup_request,
        model,
    )

    results = []

    for scenario, days in SCENARIOS:

        request = PipelineRequest(
            site_id="Lamb",
            building_id="Lamb_assembly_Tasha",
            start_date=START_DATE,
            end_date=(
                START_DATE + timedelta(days=days - 1)
            ),
        )

        reference = None

        print(f"\nSCENARIO: {scenario}")

        for repeat in range(1, REPEATS + 1):

            result, predictions = execute_forecasting(
                request,
                model,
            )

            if reference is None:

                reference = predictions.copy()

            result.update({
                "scenario": scenario,

                "days": days,

                "repeat": repeat,

                "registry_version": (
                    model.registry_version
                ),

                "expected_records": days * 24,

                "repeat_predictions_equivalent": bool(
                    np.array_equal(
                        predictions,
                        reference,
                    )
                ),
            })

            results.append(result)

            print(
                f"Run {repeat}/{REPEATS} | "
                f"Records: {result['records']} | "
                f"Time: "
                f"{result['total_execution_ms']:.2f} ms | "
                f"Peak RAM: "
                f"{result['peak_memory_mib']:.2f} MiB"
            )

    report = pd.DataFrame(results)

    summary = (
        report.groupby(
            ["scenario", "days"],
            sort=False,
        )
        .agg(
            records=("records", "first"),

            repeats=("repeat", "count"),

            mean_loading_ms=(
                "data_loading_ms", "mean"
            ),

            mean_quality_ms=(
                "data_quality_ms", "mean"
            ),

            mean_feature_forecasting_ms=(
                "feature_and_forecasting_ms", "mean"
            ),

            mean_output_ms=(
                "output_and_metrics_ms", "mean"
            ),

            mean_execution_ms=(
                "total_execution_ms", "mean"
            ),

            median_execution_ms=(
                "total_execution_ms", "median"
            ),

            minimum_execution_ms=(
                "total_execution_ms", "min"
            ),

            maximum_execution_ms=(
                "total_execution_ms", "max"
            ),

            mean_throughput=(
                "throughput_records_per_second", "mean"
            ),

            peak_memory_mib=(
                "peak_memory_mib", "max"
            ),

            additional_peak_memory_mib=(
                "additional_peak_memory_mib", "max"
            ),
        )
        .reset_index()
    )

    summary["registry_version"] = (
        model.registry_version
    )

    summary["model_loading_seconds"] = (
        model_loading_seconds
    )

    timing_columns = [
        "data_loading_ms",
        "data_quality_ms",
        "feature_and_forecasting_ms",
        "output_and_metrics_ms",
        "total_execution_ms",
    ]

    stage_totals = report[
        timing_columns[:-1]
    ].sum(axis=1)

    checks = {
        "Registry version correct": (
            model.registry_version == "2"
        ),

        "Model loading time valid": (
            np.isfinite(model_loading_seconds)
            and model_loading_seconds > 0
        ),

        "Five performance scenarios completed": (
            len(summary) == 5
        ),

        "All repetitions completed": (
            len(report) == 25
        ),

        "Five repetitions per scenario": (
            summary["repeats"].eq(5).all()
        ),

        "Expected record counts correct": (
            report["records"]
            .eq(report["expected_records"]).all()
        ),

        "All timing values finite": (
            np.isfinite(
                report[timing_columns].to_numpy()
            ).all()
        ),

        "All timing values non-negative": (
            report[timing_columns].ge(0).all().all()
        ),

        "Total execution times positive": (
            report["total_execution_ms"].gt(0).all()
        ),

        "Stage timing accounting correct": (
            np.allclose(
                stage_totals,
                report["total_execution_ms"],
                rtol=1e-9,
                atol=1e-6,
            )
        ),

        "Throughput values finite": (
            np.isfinite(
                report["throughput_records_per_second"]
            ).all()
        ),

        "Throughput values positive": (
            report["throughput_records_per_second"]
            .gt(0).all()
        ),

        "Throughput calculation correct": (
            np.allclose(
                report["throughput_records_per_second"],
                report["records"]
                / (report["total_execution_ms"] / 1000),
            )
        ),

        "Memory measurements finite": (
            np.isfinite(
                report[
                    [
                        "baseline_memory_mib",
                        "peak_memory_mib",
                        "additional_peak_memory_mib",
                    ]
                ].to_numpy()
            ).all()
        ),

        "Peak memory positive": (
            report["peak_memory_mib"].gt(0).all()
        ),

        "Peak memory accounting correct": (
            report["peak_memory_mib"]
            .ge(report["baseline_memory_mib"]).all()
        ),

        "Additional memory non-negative": (
            report["additional_peak_memory_mib"]
            .ge(0).all()
        ),

        "Repeated predictions identical": (
            report["repeat_predictions_equivalent"].all()
        ),

        "All predictions finite": (
            report["predictions_finite"].all()
        ),

        "All predictions non-negative": (
            report["predictions_nonnegative"].all()
        ),

        "Actual record accounting correct": (
            (
                report["evaluated_records"]
                + report["unevaluated_records"]
            ).eq(report["records"]).all()
        ),

        "No records dropped": (
            report["records_dropped"].eq(0).all()
        ),

        "Registry version consistent": (
            report["registry_version"]
            .eq(model.registry_version).all()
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
    print("PERFORMANCE VALIDATION")
    print("=" * 70)

    for name, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'} | {name}"
        )

    assert all(checks.values()), (
        "Forecasting performance validation failed."
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    detail_path = REPORT_DIR / (
        "pipeline_forecasting_performance_detail_"
        f"v{model.registry_version}.csv"
    )

    summary_path = REPORT_DIR / (
        "pipeline_forecasting_performance_summary_"
        f"v{model.registry_version}.csv"
    )

    report.to_csv(detail_path, index=False)

    summary.to_csv(summary_path, index=False)

    print("\nPERFORMANCE SUMMARY")

    print(
        summary[
            [
                "scenario",
                "records",
                "mean_execution_ms",
                "mean_throughput",
                "peak_memory_mib",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.2f}",
        )
    )

    print("\nEXECUTION SUMMARY")

    print("Registry version:", model.registry_version)

    print("Scenarios:", len(summary))

    print("Measured executions:", len(report))

    print("Warm-up executions: 1")

    print("Total forecast records:", report["records"].sum())

    print(
        "Model loading time:",
        f"{model_loading_seconds:.4f} seconds"
    )

    print(
        "Maximum observed process memory:",
        f"{report['peak_memory_mib'].max():.2f} MiB"
    )

    print(
        "Final process memory:",
        f"{memory_mib():.2f} MiB"
    )

    print(
        "Detail report:",
        detail_path.relative_to(PROJECT_ROOT)
    )

    print(
        "Summary report:",
        summary_path.relative_to(PROJECT_ROOT)
    )

    print("\n" + "=" * 70)

    print(
        f"TOTAL: {sum(checks.values())}/"
        f"{len(checks)} PASSED"
    )

    print("FORECASTING PERFORMANCE VALIDATION COMPLETE")

    return report, summary


if __name__ == "__main__":
    validate_forecasting_performance()
