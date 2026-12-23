"""Benchmark registry inference latency, throughput and memory usage."""

import gc
import time
import threading

import numpy as np
import pandas as pd
import psutil

from src.forecasting import EnergyForecaster

from mlops.registry_inference import RegistryForecaster

from mlops.validate_model_registry import (
    prepare_registry_validation_data,
)

from mlops.mlflow_config import (
    PROJECT_ROOT,
    configure_mlflow,
    REGISTERED_MODEL_NAME,
)


BATCH_SIZES = (1, 24, 168, 1000, 2208, 10000)
REPEATS = 5
MEMORY_INTERVAL_SECONDS = 0.01

PROCESS = psutil.Process()


def memory_mib():
    """Return current process resident memory."""

    return PROCESS.memory_info().rss / (1024 ** 2)


def measure_loading(factory):
    """Measure model initialization time and memory change."""

    gc.collect()

    before = memory_mib()
    started = time.perf_counter()

    model = factory()

    elapsed = time.perf_counter() - started
    after = memory_mib()

    return model, {
        "loading_seconds": elapsed,
        "memory_before_mib": before,
        "memory_after_mib": after,
        "memory_change_mib": after - before,
    }


def benchmark_model(model, inputs, expected):
    """Measure repeated inference performance."""

    model.predict(inputs)

    timings = []
    consistency = []

    gc.collect()

    baseline_memory = memory_mib()
    memory_samples = [baseline_memory]

    stop = threading.Event()

    def monitor_memory():

        while not stop.is_set():

            memory_samples.append(memory_mib())

            stop.wait(MEMORY_INTERVAL_SECONDS)

    monitor = threading.Thread(
        target=monitor_memory,
        daemon=True,
    )

    monitor.start()

    try:

        for _ in range(REPEATS):

            started = time.perf_counter()

            predictions = np.asarray(
                model.predict(inputs),
                dtype=np.float64,
            )

            elapsed = time.perf_counter() - started

            timings.append(elapsed)

            consistency.append(
                predictions.shape == expected.shape
                and np.isfinite(predictions).all()
                and (predictions >= 0).all()
                and np.allclose(
                    predictions,
                    expected,
                    rtol=1e-9,
                    atol=1e-9,
                )
            )

    finally:

        stop.set()
        monitor.join()

    memory_samples.append(memory_mib())

    mean_seconds = float(np.mean(timings))

    return {
        "batch_size": len(inputs),
        "repeats": REPEATS,
        "mean_latency_ms": mean_seconds * 1000,
        "median_latency_ms": float(
            np.median(timings) * 1000
        ),
        "p95_latency_ms": float(
            np.percentile(timings, 95) * 1000
        ),
        "min_latency_ms": float(
            np.min(timings) * 1000
        ),
        "max_latency_ms": float(
            np.max(timings) * 1000
        ),
        "throughput_records_per_second": (
            len(inputs) / mean_seconds
        ),
        "baseline_memory_mib": baseline_memory,
        "sampled_peak_memory_mib": max(memory_samples),
        "sampled_memory_increase_mib": (
            max(memory_samples) - baseline_memory
        ),
        "predictions_consistent": bool(
            all(consistency)
        ),
    }


def validate_inference_performance():
    """Benchmark original and registered forecasting models."""

    client = configure_mlflow()

    expected_registry_version = str(
        client.get_model_version_by_alias(
            REGISTERED_MODEL_NAME,
            "champion",
        ).version
    )


    print("\nLOADING ORIGINAL MODEL")

    original, original_loading = measure_loading(
        EnergyForecaster
    )

    print("\nLOADING REGISTRY MODEL")

    registry, registry_loading = measure_loading(
        RegistryForecaster
    )

    inputs, _ = prepare_registry_validation_data()

    repetitions = int(
        np.ceil(max(BATCH_SIZES) / len(inputs))
    )

    benchmark_inputs = pd.concat(
        [inputs] * repetitions,
        ignore_index=True,
    ).iloc[:max(BATCH_SIZES)]

    results = []

    print("\nINFERENCE PERFORMANCE BENCHMARK")
    print("=" * 80)

    for batch_size in BATCH_SIZES:

        batch = benchmark_inputs.iloc[
            :batch_size
        ].copy()

        expected = np.asarray(
            original.predict(batch),
            dtype=np.float64,
        )

        for name, model in [
            ("Original", original),
            ("Registry", registry),
        ]:

            result = benchmark_model(
                model,
                batch,
                expected,
            )

            result["model_source"] = name

            results.append(result)

            print(
                f"{name:<10}"
                f" | Batch: {batch_size:>5,}"
                f" | Mean: "
                f"{result['mean_latency_ms']:>10.3f} ms"
                f" | Throughput: "
                f"{result['throughput_records_per_second']:>10,.2f}"
                f" records/s"
            )

    summary = pd.DataFrame(results)

    original_results = summary.loc[
        summary["model_source"] == "Original"
    ]

    registry_results = summary.loc[
        summary["model_source"] == "Registry"
    ]

    loading_summary = pd.DataFrame([
        {
            "model_source": "Original",
            **original_loading,
        },
        {
            "model_source": "Registry",
            **registry_loading,
        },
    ])

    latency_columns = [
        "mean_latency_ms",
        "median_latency_ms",
        "p95_latency_ms",
        "min_latency_ms",
        "max_latency_ms",
    ]

    latency_values = summary[
        latency_columns
    ].to_numpy()

    checks = {
        "Original model loaded": (
            original.model is not None
        ),

        "Registry model loaded": (
            registry.model is not None
        ),

        "Original loading time valid": (
            np.isfinite(
                original_loading["loading_seconds"]
            )
            and original_loading["loading_seconds"] > 0
        ),

        "Registry loading time valid": (
            np.isfinite(
                registry_loading["loading_seconds"]
            )
            and registry_loading["loading_seconds"] > 0
        ),

        "Historical source records available": (
            len(inputs) == 2208
        ),

        "Input feature count correct": (
            inputs.shape[1] == 47
        ),

        "Benchmark batch sizes complete": (
            set(summary["batch_size"])
            == set(BATCH_SIZES)
        ),

        "Original benchmark complete": (
            len(original_results) == len(BATCH_SIZES)
        ),

        "Registry benchmark complete": (
            len(registry_results) == len(BATCH_SIZES)
        ),

        "Expected benchmark scenarios complete": (
            len(summary) == 12
        ),

        "Repeated inference count correct": (
            summary["repeats"].sum() == 60
        ),

        "Latency measurements finite": (
            np.isfinite(latency_values).all()
        ),

        "Latency measurements positive": (
            (latency_values > 0).all()
        ),

        "Latency ranges consistent": (
            (
                summary["min_latency_ms"]
                <= summary["median_latency_ms"]
            ).all()
            and (
                summary["median_latency_ms"]
                <= summary["max_latency_ms"]
            ).all()
        ),

        "Throughput measurements finite": (
            np.isfinite(
                summary[
                    "throughput_records_per_second"
                ]
            ).all()
        ),

        "Throughput measurements positive": (
            (
                summary[
                    "throughput_records_per_second"
                ] > 0
            ).all()
        ),

        "Memory measurements finite": (
            np.isfinite(
                summary["sampled_peak_memory_mib"]
            ).all()
        ),

        "Memory measurements positive": (
            (
                summary["sampled_peak_memory_mib"] > 0
            ).all()
        ),

        "Memory peak consistent": (
            (
                summary["sampled_peak_memory_mib"]
                >= summary["baseline_memory_mib"]
            ).all()
        ),

        "Original predictions consistent": (
            original_results[
                "predictions_consistent"
            ].all()
        ),

        "Registry predictions consistent": (
            registry_results[
                "predictions_consistent"
            ].all()
        ),

        "Large batch inference successful": (
            registry_results.loc[
                registry_results["batch_size"] == 10000,
                "predictions_consistent",
            ].all()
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

    print("\n" + "=" * 80)
    print("PERFORMANCE VALIDATION CHECKS")
    print("=" * 80)

    for name, passed in checks.items():

        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    print("\nMODEL LOADING SUMMARY")
    print("Registry version:", expected_registry_version)

    for name, result in [
        ("Original", original_loading),
        ("Registry", registry_loading),
    ]:

        print(
            f"{name}: "
            f"{result['loading_seconds']:.4f} seconds"
        )

    print("\nREGISTRY INFERENCE SUMMARY")

    for _, row in registry_results.iterrows():

        print(
            f"Batch {int(row['batch_size']):>5,}"
            f" | Mean latency: "
            f"{row['mean_latency_ms']:.3f} ms"
            f" | Throughput: "
            f"{row['throughput_records_per_second']:,.2f}"
            f" records/s"
        )

    print("\nMEMORY SUMMARY")

    print(
        "Sampled peak process memory: "
        f"{summary['sampled_peak_memory_mib'].max():.2f} MiB"
    )

    print(
        "Final process memory: "
        f"{memory_mib():.2f} MiB"
    )

    print("\n" + "=" * 80)
    print(
        f"TOTAL: {sum(checks.values())}"
        f"/{len(checks)} PASSED"
    )

    assert all(checks.values()), (
        "Inference performance validation failed."
    )

    report_dir = PROJECT_ROOT / "reports" / "mlops"

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    performance_path = (
        report_dir
        / (
            "inference_performance_validation_"
            f"v{expected_registry_version}.csv"
        )
    )

    loading_path = (
        report_dir
        / (
            "model_loading_performance_"
            f"v{expected_registry_version}.csv"
        )
    )

    summary.to_csv(
        performance_path,
        index=False,
    )

    loading_summary.to_csv(
        loading_path,
        index=False,
    )

    print(f"\nReport saved: {performance_path}")
    print(f"Report saved: {loading_path}")

    print("\nINFERENCE PERFORMANCE VALIDATION COMPLETE")

    return checks


if __name__ == "__main__":
    validate_inference_performance()
