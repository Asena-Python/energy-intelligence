"""Multi-site end-to-end historical inference regression."""

from datetime import date
from pathlib import Path
from time import perf_counter
import json
import math

import numpy as np
import pandas as pd

from pipeline.contracts import PipelineRequest

from pipeline.orchestrator import (
    EnergyInferencePipeline,
)

from pipeline.serialization import (
    serialize_pipeline_result,
)

from pipeline.result_validation import (
    EXPECTED_RESULT_FIELDS,
    validate_pipeline_result,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_ROOT / "reports" / "mlops"

SCENARIO_PATH = (
    REPORT_DIR / "pipeline_e2e_scenarios_v2.csv"
)

OUTPUT_PATH = (
    REPORT_DIR / "pipeline_e2e_validation_v2.csv"
)


def validate_e2e_pipeline():
    """Execute and validate all selected regression scenarios."""

    print("=" * 70)
    print("MULTI-SITE END-TO-END REGRESSION VALIDATION")
    print("=" * 70)

    scenarios = pd.read_csv(SCENARIO_PATH)

    assert len(scenarios) == 100
    assert scenarios["building_id"].is_unique
    assert scenarios["scenario_id"].is_unique
    assert scenarios["site_id"].nunique() == 19

    print("\nInitializing pipeline...", flush=True)

    pipeline = EnergyInferencePipeline()

    info = pipeline.get_pipeline_info()

    model_identity = id(pipeline.model)

    inventory = pipeline.risk_inventory.copy(
        deep=True
    )

    thresholds = pipeline.thresholds.copy(
        deep=True
    )

    inspection = pipeline.inspection_plan.copy(
        deep=True
    )

    quality_plan = pipeline.data_quality_plan.copy(
        deep=True
    )

    indexed_inventory = inventory.set_index(
        "building_id"
    )

    print("\nREGRESSION CONFIGURATION")

    print("Scenarios:", len(scenarios))
    print("Sites:", scenarios["site_id"].nunique())

    print(
        "Registry version:",
        info["model_metadata"]["registry_version"],
    )

    print(
        "Expected hourly records:",
        scenarios["expected_hourly_records"].sum(),
    )

    rows = []

    started = perf_counter()

    print("\nEND-TO-END EXECUTION STARTED\n")

    for index, scenario in enumerate(
        scenarios.itertuples(index=False),
        start=1,
    ):

        request = PipelineRequest(
            site_id=scenario.site_id,
            building_id=scenario.building_id,
            start_date=date.fromisoformat(
                scenario.start_date
            ),
            end_date=date.fromisoformat(
                scenario.end_date
            ),
        )

        reference = indexed_inventory.loc[
            request.building_id
        ]

        scenario_started = perf_counter()

        row = {
            "scenario_id": scenario.scenario_id,
            "building_id": request.building_id,
            "site_id": request.site_id,
            "primaryspaceusage":
                scenario.primaryspaceusage,
            "risk_assessment_status":
                scenario.risk_assessment_status,
            "inspection_priority":
                scenario.inspection_priority,
            "expected_hourly_records":
                scenario.expected_hourly_records,
        }

        try:

            result = pipeline.run(request)

            execution = result.execution_summary

            quality = result.data_quality_summary

            forecasts = result.forecast_results

            anomalies = result.anomaly_results

            events = result.anomaly_events

            risk = execution["risk_summary"]

            anomaly_summary = execution[
                "anomaly_summary"
            ]

            metrics = execution["forecast_metrics"]

            validation = execution[
                "result_validation"
            ]

            independent = validate_pipeline_result(
                result,
                request,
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
                perf_counter() - serialization_started
            )

            expected_score = reference[
                "composite_risk_score"
            ]

            actual_score = risk[
                "composite_risk_score"
            ]

            score_match = (
                actual_score is None
                if pd.isna(expected_score)
                else (
                    actual_score is not None
                    and math.isclose(
                        actual_score,
                        float(expected_score),
                        rel_tol=1e-10,
                        abs_tol=1e-10,
                    )
                )
            )

            candidate_count = int(
                anomalies["is_anomaly"]
                .fillna(False)
                .sum()
            )

            checks = {
                "request_identity_match":
                    result.request_metadata[
                        "building_id"
                    ] == request.building_id
                    and result.request_metadata[
                        "site_id"
                    ] == request.site_id,

                "request_window_match":
                    result.request_metadata[
                        "start_date"
                    ] == scenario.start_date
                    and result.request_metadata[
                        "end_date"
                    ] == scenario.end_date,

                "registry_version_match":
                    str(result.model_metadata[
                        "registry_version"
                    ]) == str(info["model_metadata"][
                        "registry_version"
                    ]),

                "model_instance_reused":
                    id(pipeline.model)
                    == model_identity,

                "hourly_records_preserved":
                    len(forecasts)
                    == len(anomalies)
                    == quality["loaded_records"]
                    == execution["loaded_records"],

                "expected_record_accounting":
                    len(forecasts)
                    + quality["missing_hourly_records"]
                    == scenario.expected_hourly_records,

                "actual_record_accounting":
                    quality["valid_actual_records"]
                    + quality["excluded_actual_records"]
                    == len(forecasts),

                "forecast_evaluation_accounting":
                    metrics["evaluated_records"]
                    == quality["valid_actual_records"],

                "forecast_values_valid":
                    np.isfinite(
                        forecasts["predicted_kwh"]
                    ).all()
                    and forecasts["predicted_kwh"]
                    .ge(0).all(),

                "anomaly_evaluation_accounting":
                    anomaly_summary["coverage"][
                        "evaluated_records"
                    ]
                    + anomaly_summary["coverage"][
                        "unevaluated_records"
                    ]
                    == len(anomalies),

                "anomaly_requires_valid_actual":
                    not (
                        anomalies["anomaly_evaluated"]
                        & ~forecasts["actual_available"]
                    ).any(),

                "anomaly_candidate_accounting":
                    candidate_count
                    == anomaly_summary[
                        "hourly_anomalies"
                    ]["anomaly_candidate_records"],

                "event_accounting":
                    int(events["anomaly_hours"].sum())
                    == candidate_count,

                "event_count_match":
                    len(events)
                    == anomaly_summary["events"][
                        "total_events"
                    ],

                "historical_risk_score_match":
                    score_match,

                "risk_assessment_status_match":
                    risk["assessment_status"]
                    == reference["risk_assessment_status"],

                "inspection_priority_match":
                    risk["inspection_priority"]
                    == reference["inspection_priority"],

                "historical_scope_preserved":
                    risk["assessment_scope"]
                    == "Historical Assessment",

                "historical_limitation_preserved":
                    risk["methodology"][
                        "may_include_data_outside_requested_window"
                    ] is True,

                "recommendation_accounting":
                    len(result.inspection_recommendations[
                        "recommended_actions"
                    ]) == risk["recommendation_count"],

                "automatic_validation_passed":
                    validation["validation_passed"]
                    is True
                    and validation["passed_checks"]
                    == validation["total_checks"]
                    == 46,

                "independent_validation_equivalent":
                    validation == independent,

                "serialized_contract_preserved":
                    tuple(payload)
                    == EXPECTED_RESULT_FIELDS,

                "serialized_forecast_records_preserved":
                    payload["forecast_results"][
                        "record_count"
                    ] == len(forecasts),

                "serialized_anomaly_records_preserved":
                    payload["anomaly_results"][
                        "record_count"
                    ] == len(anomalies),

                "serialized_event_records_preserved":
                    payload["anomaly_events"][
                        "record_count"
                    ] == len(events),

                "strict_json_roundtrip":
                    json.loads(encoded) == payload,

                "methodology_preserved":
                    all(
                        value is False
                        for value in execution[
                            "methodology"
                        ].values()
                    ),

                "no_records_dropped":
                    execution["records_dropped"] == 0,

                "execution_completed":
                    execution["execution_status"]
                    == "Completed"
                    and execution["completed_stages"]
                    == 8,
            }

            checks = {
                name: bool(passed)
                for name, passed in checks.items()
            }

            row.update({
                "loaded_records":
                    len(forecasts),

                "valid_actual_records":
                    quality["valid_actual_records"],

                "excluded_actual_records":
                    quality["excluded_actual_records"],

                "missing_hourly_records":
                    quality["missing_hourly_records"],

                "forecast_mae_kwh":
                    metrics["mae_kwh"],

                "forecast_rmse_kwh":
                    metrics["rmse_kwh"],

                "evaluated_anomaly_records":
                    anomaly_summary["coverage"][
                        "evaluated_records"
                    ],

                "unevaluated_anomaly_records":
                    anomaly_summary["coverage"][
                        "unevaluated_records"
                    ],

                "anomaly_candidate_records":
                    candidate_count,

                "anomaly_events":
                    len(events),

                "historical_risk_score":
                    actual_score,

                "recommendation_count":
                    risk["recommendation_count"],

                "internal_validation_checks":
                    validation["passed_checks"],

                "pipeline_execution_seconds":
                    execution["total_execution_seconds"],

                "result_validation_seconds":
                    execution["result_validation_seconds"],

                "serialization_seconds":
                    serialization_seconds,

                "json_payload_size_kib":
                    len(encoded.encode("utf-8")) / 1024,

                **checks,

                "validation_passed":
                    all(checks.values()),

                "error_type": "",

                "error_message": "; ".join(
                    name
                    for name, passed in checks.items()
                    if not passed
                ),
            })

        except Exception as error:

            row.update({
                "validation_passed": False,
                "error_type": type(error).__name__,
                "error_message": str(error),
            })

            print(
                f"FAIL | {request.building_id} | "
                f"{type(error).__name__}: {error}",
                flush=True,
            )

        row["scenario_total_seconds"] = (
            perf_counter() - scenario_started
        )

        rows.append(row)

        if index % 10 == 0 or index == len(scenarios):

            print(
                f"[{index}/{len(scenarios)}] "
                f"Scenarios processed | "
                f"Elapsed: "
                f"{perf_counter() - started:.2f}s",
                flush=True,
            )

    report = pd.DataFrame(rows)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    passed = report.loc[
        report["validation_passed"].eq(True)
    ]

    failed = report.loc[
        ~report["validation_passed"].eq(True)
    ]

    print("\n" + "=" * 70)
    print("END-TO-END REGRESSION SUMMARY")
    print("=" * 70)

    print("Total scenarios:", len(report))
    print("Passed scenarios:", len(passed))
    print("Failed scenarios:", len(failed))

    print(
        "Total execution seconds:",
        round(perf_counter() - started, 4),
    )

    print("\nREPORT SAVED")

    print("Path:", OUTPUT_PATH.resolve())
    print("Report shape:", report.shape)

    if not failed.empty:

        print("\nFAILED SCENARIOS")

        print(
            failed[
                [
                    "building_id",
                    "error_type",
                    "error_message",
                ]
            ].to_string(index=False)
        )

        raise RuntimeError(
            "End-to-end regression contains failed scenarios."
        )

    check_columns = list(checks)

    aggregate_checks = {
        "All 100 scenarios executed":
            len(report) == 100,

        "All scenarios passed":
            len(passed) == len(report),

        "All sites covered":
            report["site_id"].nunique() == 19,

        "Scenario identities preserved":
            report["scenario_id"].tolist()
            == scenarios["scenario_id"].tolist(),

        "Building identities preserved":
            report["building_id"].tolist()
            == scenarios["building_id"].tolist(),

        "All building usage categories covered":
            set(report["primaryspaceusage"])
            == set(inventory["primaryspaceusage"]),

        "All risk assessment statuses covered":
            set(report["risk_assessment_status"])
            == set(inventory["risk_assessment_status"]),

        "All inspection priorities covered":
            set(report["inspection_priority"])
            == set(inventory["inspection_priority"]),

        "Global hourly record accounting":
            report["loaded_records"].sum()
            + report["missing_hourly_records"].sum()
            == 16800,

        "Global actual record accounting":
            report["valid_actual_records"].sum()
            + report["excluded_actual_records"].sum()
            == report["loaded_records"].sum(),

        "Global anomaly evaluation accounting":
            report["evaluated_anomaly_records"].sum()
            + report["unevaluated_anomaly_records"].sum()
            == report["loaded_records"].sum(),

        "Missing actual scenario exercised":
            report["excluded_actual_records"].gt(0).any(),

        "Anomaly event scenario exercised":
            report["anomaly_events"].gt(0).any(),

        "Unscored risk scenario exercised":
            report["historical_risk_score"].isna().any(),

        "Scored risk scenario exercised":
            report["historical_risk_score"].notna().any(),

        "All internal validations passed":
            report["internal_validation_checks"]
            .eq(46).all(),

        "Risk inventory unchanged":
            pipeline.risk_inventory.equals(inventory),

        "Threshold registry unchanged":
            pipeline.thresholds.equals(thresholds),

        "Inspection plan unchanged":
            pipeline.inspection_plan.equals(inspection),

        "Data quality plan unchanged":
            pipeline.data_quality_plan.equals(quality_plan),

        "Model instance preserved":
            id(pipeline.model) == model_identity,
    }

    for column in check_columns:

        aggregate_checks[
            f"All scenarios | {column}"
        ] = report[column].eq(True).all()

    reloaded = pd.read_csv(OUTPUT_PATH)

    aggregate_checks.update({
        "Regression report saved":
            OUTPUT_PATH.is_file(),

        "Regression report shape preserved":
            reloaded.shape == report.shape,

        "Regression report columns preserved":
            reloaded.columns.tolist()
            == report.columns.tolist(),

        "Regression report identities preserved":
            reloaded["scenario_id"].tolist()
            == report["scenario_id"].tolist(),

        "Regression report pass flags preserved":
            reloaded["validation_passed"]
            .eq(True).all(),
    })

    print("\nGLOBAL RECORD SUMMARY")

    for column in [
        "expected_hourly_records",
        "loaded_records",
        "valid_actual_records",
        "excluded_actual_records",
        "missing_hourly_records",
        "evaluated_anomaly_records",
        "unevaluated_anomaly_records",
        "anomaly_candidate_records",
        "anomaly_events",
        "recommendation_count",
        "internal_validation_checks",
    ]:

        print(
            f"{column:<40} "
            f"{report[column].sum():,}"
        )

    print("\nPERFORMANCE SUMMARY")

    for column in [
        "pipeline_execution_seconds",
        "result_validation_seconds",
        "serialization_seconds",
        "scenario_total_seconds",
        "json_payload_size_kib",
    ]:

        values = report[column]

        print(
            f"{column:<32} "
            f"Mean: {values.mean():.4f} | "
            f"P95: {values.quantile(0.95):.4f} | "
            f"Max: {values.max():.4f}"
        )

    print("\nAGGREGATE VALIDATION CHECKS")

    for name, passed_check in aggregate_checks.items():

        print(
            f"{'PASS' if passed_check else 'FAIL'} "
            f"| {name}"
        )

    print("\n" + "=" * 70)

    print(
        f"TOTAL: {sum(aggregate_checks.values())}/"
        f"{len(aggregate_checks)} PASSED"
    )

    assert all(aggregate_checks.values()), (
        "Aggregate end-to-end validation failed."
    )

    print("MULTI-SITE END-TO-END REGRESSION COMPLETE")

    return report


if __name__ == "__main__":

    validate_e2e_pipeline()
