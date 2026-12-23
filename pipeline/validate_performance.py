"""End-to-end pipeline performance and integrity validation."""

from datetime import date, timedelta
from pathlib import Path
from time import perf_counter
from threading import Event, Thread
import json
import math

import numpy as np
import pandas as pd
import psutil

from pipeline.contracts import PipelineRequest

from pipeline.orchestrator import (
    EnergyInferencePipeline,
)

from pipeline.serialization import (
    serialize_pipeline_result,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_ROOT / "reports" / "mlops"

DETAIL_PATH = (
    REPORT_DIR
    / "pipeline_e2e_performance_detail_v2.csv"
)

SUMMARY_PATH = (
    REPORT_DIR
    / "pipeline_e2e_performance_summary_v2.csv"
)

REPEATS = 5

SCENARIOS = {
    "1 Day": 1,
    "7 Days": 7,
    "30 Days": 30,
    "60 Days": 60,
    "Full Test Period": 92,
}


def rss_mib(process):
    """Return current process resident memory in MiB."""

    return process.memory_info().rss / (1024 ** 2)


def validate_pipeline_performance():
    """Benchmark complete historical inference execution."""

    print("=" * 70)
    print("END-TO-END PIPELINE PERFORMANCE VALIDATION")
    print("=" * 70)

    process = psutil.Process()

    memory_before_initialization = rss_mib(process)

    started = perf_counter()

    pipeline = EnergyInferencePipeline()

    initialization_seconds = (
        perf_counter() - started
    )

    memory_after_initialization = rss_mib(process)

    model_identity = id(pipeline.model)

    info = pipeline.get_pipeline_info()

    start_date = date(2017, 10, 1)

    def make_request(days):

        return PipelineRequest(
            site_id="Lamb",
            building_id="Lamb_assembly_Tasha",
            start_date=start_date,
            end_date=(
                start_date
                + timedelta(days=days - 1)
            ),
        )

    print("\nPERFORMANCE CONFIGURATION")

    print("Scenarios:", len(SCENARIOS))
    print("Repeats per scenario:", REPEATS)

    print(
        "Registry version:",
        info["model_metadata"]["registry_version"],
    )

    print(
        "Initialization seconds:",
        round(initialization_seconds, 4),
    )

    print(
        "Memory before initialization MiB:",
        round(memory_before_initialization, 2),
    )

    print(
        "Memory after initialization MiB:",
        round(memory_after_initialization, 2),
    )

    print("\nExecuting warm-up request...", flush=True)

    warmup_request = make_request(7)

    warmup_result = pipeline.run(warmup_request)

    warmup_payload = serialize_pipeline_result(
        warmup_result,
        warmup_request,
    )

    assert warmup_result.execution_summary[
        "result_validation"
    ]["validation_passed"]

    del warmup_result
    del warmup_payload

    rows = []

    benchmark_started = perf_counter()

    for name, days in SCENARIOS.items():

        request = make_request(days)

        expected_records = days * 24

        print(
            f"\nSCENARIO: {name} | "
            f"{expected_records} expected records",
            flush=True,
        )

        for repeat in range(1, REPEATS + 1):

            memory_before = rss_mib(process)

            samples = [memory_before]

            stop = Event()

            def sample_memory():

                while not stop.is_set():

                    samples.append(
                        rss_mib(process)
                    )

                    stop.wait(0.01)

            sampler = Thread(
                target=sample_memory,
                daemon=True,
            )

            sampler.start()

            try:

                total_started = perf_counter()

                result = pipeline.run(request)

                pipeline_wall_seconds = (
                    perf_counter() - total_started
                )

                serialization_started = perf_counter()

                payload = serialize_pipeline_result(
                    result,
                    request,
                )

                encoded = json.dumps(
                    payload,
                    allow_nan=False,
                    ensure_ascii=False,
                )

                serialization_seconds = (
                    perf_counter()
                    - serialization_started
                )

                total_seconds = (
                    perf_counter() - total_started
                )

                payload_size_kib = (
                    len(encoded.encode("utf-8"))
                    / 1024
                )

                roundtrip_valid = (
                    json.loads(encoded) == payload
                )

                memory_after = rss_mib(process)

                samples.append(memory_after)

            finally:

                stop.set()

                sampler.join()

            sampled_peak = max(samples)

            execution = result.execution_summary

            validation = execution[
                "result_validation"
            ]

            loaded_records = len(
                result.forecast_results
            )

            checks = {
                "record_count_valid":
                    loaded_records
                    == expected_records
                    == len(result.anomaly_results),

                "validation_passed":
                    validation["validation_passed"]
                    is True
                    and validation["passed_checks"]
                    == 46,

                "serialization_valid":
                    roundtrip_valid,

                "model_reused":
                    id(pipeline.model)
                    == model_identity,

                "no_records_dropped":
                    execution["records_dropped"] == 0,

                "timings_valid":
                    all(
                        math.isfinite(value)
                        and value >= 0
                        for value in [
                            pipeline_wall_seconds,
                            serialization_seconds,
                            total_seconds,
                        ]
                    )
                    and total_seconds > 0,

                "memory_measurement_valid":
                    sampled_peak
                    >= memory_before
                    and sampled_peak
                    >= memory_after,

                "payload_size_valid":
                    payload_size_kib > 0,
            }

            checks = {
                key: bool(value)
                for key, value in checks.items()
            }

            row = {
                "scenario": name,
                "days": days,
                "repeat": repeat,
                "expected_records": expected_records,
                "loaded_records": loaded_records,
                "anomaly_events":
                    len(result.anomaly_events),

                "registry_version":
                    str(result.model_metadata[
                        "registry_version"
                    ]),

                "pipeline_wall_seconds":
                    pipeline_wall_seconds,

                "pipeline_reported_seconds":
                    execution["total_execution_seconds"],

                "result_validation_seconds":
                    execution["result_validation_seconds"],

                "serialization_seconds":
                    serialization_seconds,

                "total_seconds":
                    total_seconds,

                "records_per_second":
                    loaded_records / total_seconds,

                "payload_size_kib":
                    payload_size_kib,

                "memory_before_mib":
                    memory_before,

                "memory_after_mib":
                    memory_after,

                "sampled_peak_rss_mib":
                    sampled_peak,

                "sampled_memory_increase_mib":
                    sampled_peak - memory_before,

                "memory_sample_count":
                    len(samples),

                **{
                    f"stage_{key}_seconds": value
                    for key, value in execution[
                        "stage_timings_seconds"
                    ].items()
                },

                **checks,

                "all_checks_passed":
                    all(checks.values()),
            }

            rows.append(row)

            print(
                f"  Repeat {repeat}/{REPEATS} | "
                f"Total: {total_seconds:.4f}s | "
                f"Payload: {payload_size_kib:.2f} KiB | "
                f"Peak RSS: {sampled_peak:.2f} MiB | "
                f"{'PASS' if all(checks.values()) else 'FAIL'}",
                flush=True,
            )

            del result
            del payload
            del encoded

    detail = pd.DataFrame(rows)

    summary = (
        detail.groupby(
            ["scenario", "days"],
            sort=False,
        )
        .agg(
            repetitions=("repeat", "count"),

            records_per_request=(
                "loaded_records",
                "first",
            ),

            mean_pipeline_seconds=(
                "pipeline_wall_seconds",
                "mean",
            ),

            mean_validation_seconds=(
                "result_validation_seconds",
                "mean",
            ),

            mean_serialization_seconds=(
                "serialization_seconds",
                "mean",
            ),

            mean_total_seconds=(
                "total_seconds",
                "mean",
            ),

            median_total_seconds=(
                "total_seconds",
                "median",
            ),

            p95_total_seconds=(
                "total_seconds",
                lambda values: values.quantile(0.95),
            ),

            max_total_seconds=(
                "total_seconds",
                "max",
            ),

            mean_records_per_second=(
                "records_per_second",
                "mean",
            ),

            mean_payload_size_kib=(
                "payload_size_kib",
                "mean",
            ),

            max_sampled_rss_mib=(
                "sampled_peak_rss_mib",
                "max",
            ),

            max_sampled_memory_increase_mib=(
                "sampled_memory_increase_mib",
                "max",
            ),

            passed_repetitions=(
                "all_checks_passed",
                "sum",
            ),
        )
        .reset_index()
        .sort_values("days")
        .reset_index(drop=True)
    )

    stage_columns = [
        column
        for column in detail.columns
        if column.startswith("stage_")
        and column.endswith("_seconds")
    ]

    stage_summary = (
        detail[stage_columns]
        .mean()
        .sort_values(ascending=False)
    )

    checks = {
        "Five performance scenarios executed":
            detail["scenario"].nunique() == 5,

        "Twenty-five repetitions executed":
            len(detail) == 25,

        "Five repetitions per scenario":
            detail.groupby("scenario")
            .size().eq(5).all(),

        "All expected records processed":
            detail["loaded_records"].sum()
            == 22800,

        "All record counts correct":
            detail["record_count_valid"].all(),

        "All automatic validations passed":
            detail["validation_passed"].all(),

        "All JSON round-trips passed":
            detail["serialization_valid"].all(),

        "Model reused for all requests":
            detail["model_reused"].all(),

        "Single registry version preserved":
            detail["registry_version"].nunique() == 1,

        "No hourly records dropped":
            detail["no_records_dropped"].all(),

        "All execution timings valid":
            detail["timings_valid"].all(),

        "All memory measurements valid":
            detail["memory_measurement_valid"].all(),

        "All payload sizes valid":
            detail["payload_size_valid"].all(),

        "All repetitions passed":
            detail["all_checks_passed"].all(),

        "Eight execution stages measured":
            len(stage_columns) == 8,

        "Stage timings finite":
            np.isfinite(
                detail[stage_columns].to_numpy()
            ).all(),

        "Stage timings nonnegative":
            detail[stage_columns].ge(0).all().all(),

        "Validation timings finite":
            np.isfinite(
                detail["result_validation_seconds"]
            ).all(),

        "Validation timings nonnegative":
            detail["result_validation_seconds"]
            .ge(0).all(),

        "Positive throughput":
            detail["records_per_second"].gt(0).all(),

        "Total duration includes pipeline":
            detail["total_seconds"]
            .ge(detail["pipeline_wall_seconds"])
            .all(),

        "Total duration includes serialization":
            detail["total_seconds"]
            .ge(detail["serialization_seconds"])
            .all(),

        "Reported duration within wall duration":
            detail["pipeline_wall_seconds"]
            .ge(detail["pipeline_reported_seconds"])
            .all(),

        "Performance summary complete":
            len(summary) == 5,

        "Summary repetitions correct":
            summary["passed_repetitions"]
            .eq(5).all(),

        "Full test window exercised":
            detail["loaded_records"].max() == 2208,

        "Initialization timing valid":
            math.isfinite(initialization_seconds)
            and initialization_seconds > 0,

        "Pipeline model identity preserved":
            id(pipeline.model) == model_identity,
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    detail.to_csv(
        DETAIL_PATH,
        index=False,
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    detail_reload = pd.read_csv(DETAIL_PATH)

    summary_reload = pd.read_csv(SUMMARY_PATH)

    checks.update({
        "Detail report saved":
            DETAIL_PATH.is_file(),

        "Summary report saved":
            SUMMARY_PATH.is_file(),

        "Detail report shape preserved":
            detail_reload.shape == detail.shape,

        "Summary report shape preserved":
            summary_reload.shape == summary.shape,

        "Detail pass flags preserved":
            detail_reload["all_checks_passed"]
            .eq(True).all(),

        "Summary pass counts preserved":
            summary_reload["passed_repetitions"]
            .eq(5).all(),
    })

    print("\n" + "=" * 70)
    print("PERFORMANCE SUMMARY")
    print("=" * 70)

    display_columns = [
        "scenario",
        "records_per_request",
        "mean_total_seconds",
        "p95_total_seconds",
        "mean_records_per_second",
        "mean_payload_size_kib",
        "max_sampled_rss_mib",
    ]

    print(
        summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nAVERAGE EXECUTION STAGE DURATIONS")

    print(
        stage_summary.round(6).to_string()
    )

    print("\nRESOURCE SUMMARY")

    print(
        "Initialization seconds:",
        round(initialization_seconds, 4),
    )

    print(
        "Benchmark elapsed seconds:",
        round(
            perf_counter() - benchmark_started,
            4,
        ),
    )

    print(
        "Total processed records:",
        f'{detail["loaded_records"].sum():,}',
    )

    print(
        "Maximum sampled RSS MiB:",
        round(
            detail["sampled_peak_rss_mib"].max(),
            2,
        ),
    )

    print(
        "Final process RSS MiB:",
        round(rss_mib(process), 2),
    )

    print("\nREPORT SUMMARY")

    print("Detail report:", DETAIL_PATH)
    print("Detail shape:", detail.shape)

    print("Summary report:", SUMMARY_PATH)
    print("Summary shape:", summary.shape)

    print("\nFINAL PERFORMANCE VALIDATION")

    for name, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'} | {name}"
        )

    print("\n" + "=" * 70)

    print(
        f"TOTAL: {sum(checks.values())}/"
        f"{len(checks)} PASSED"
    )

    assert all(checks.values()), (
        "Pipeline performance validation failed."
    )

    print("PIPELINE PERFORMANCE VALIDATION COMPLETE")

    return detail, summary


if __name__ == "__main__":

    validate_pipeline_performance()
