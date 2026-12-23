"""Multi-building anomaly detection regression validation."""

from datetime import date
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd

from pipeline.config import (
    PROJECT_ROOT,
    RISK_INVENTORY_PATH,
)

from pipeline.contracts import PipelineRequest
from pipeline.data_loader import load_historical_data
from pipeline.data_quality import assess_data_quality

from pipeline.forecasting import (
    initialize_forecaster,
    generate_forecasts,
)

from pipeline.forecast_output import build_forecast_output

from pipeline.anomaly_detection import (
    initialize_threshold_registry,
    THRESHOLD_COLUMNS,
    THRESHOLD_METADATA_COLUMNS,
)

from pipeline.anomaly_output import generate_anomaly_output

from pipeline.anomaly_events import EVENT_OUTPUT_SCHEMA

from pipeline.validate_inputs import select_validation_buildings

from src.anomaly_detection import (
    detect_anomalies,
    aggregate_anomaly_events,
)


REPORT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "mlops"
    / "pipeline_anomaly_validation_v2.csv"
)

START_DATE = date(2017, 10, 1)
END_DATE = date(2017, 10, 7)

EXPECTED_RECORDS = 168


def frames_equivalent(left, right):

    try:

        pd.testing.assert_frame_equal(
            left.reset_index(drop=True),
            right.reset_index(drop=True),
            check_dtype=False,
            check_categorical=False,
            rtol=1e-9,
            atol=1e-9,
        )

    except AssertionError:

        return False

    return True


def validate_pipeline_anomalies():

    started = perf_counter()

    print("=" * 70)
    print("MULTI-BUILDING ANOMALY REGRESSION VALIDATION")
    print("=" * 70)

    inventory = pd.read_parquet(
        RISK_INVENTORY_PATH,
        columns=[
            "site_id",
            "building_id",
            "primaryspaceusage",
        ],
    )

    selected = select_validation_buildings(
        inventory
    )

    model = initialize_forecaster()

    thresholds = initialize_threshold_registry()

    original_thresholds = thresholds.copy(
        deep=True
    )

    threshold_buildings = set(
        thresholds["building_id"]
    )

    registry_version = str(
        model.get_model_info()["registry_version"]
    )

    results = []

    print("\nVALIDATION CONFIGURATION")

    print("Selected buildings:", len(selected))

    print(
        "Selected sites:",
        selected["site_id"].nunique(),
    )

    print("Registry version:", registry_version)

    print("Start date:", START_DATE)
    print("End date:", END_DATE)

    print("\nBUILDING VALIDATION RESULTS\n")

    for number, row in enumerate(
        selected.itertuples(index=False),
        start=1,
    ):

        building_started = perf_counter()

        request = PipelineRequest(
            site_id=str(row.site_id),
            building_id=str(row.building_id),
            start_date=START_DATE,
            end_date=END_DATE,
        )

        data = load_historical_data(
            request,
            model.feature_order,
        )

        quality_data, quality_summary = (
            assess_data_quality(
                data,
                request,
            )
        )

        predictions, metadata, _, _ = (
            generate_forecasts(
                quality_data,
                model,
            )
        )

        forecasts = build_forecast_output(
            quality_data,
            predictions,
        )

        original_forecasts = forecasts.copy(
            deep=True
        )

        anomalies, events, summary = (
            generate_anomaly_output(
                forecasts,
                thresholds,
                request,
            )
        )

        coverage = summary["coverage"]

        hourly = summary["hourly_anomalies"]

        event_info = summary["events"]

        threshold_quality = summary[
            "threshold_quality"
        ]

        evaluated = anomalies.loc[
            anomalies["anomaly_evaluated"]
        ].copy()

        candidates = evaluated.loc[
            evaluated["is_anomaly"]
            .fillna(False)
        ].copy()

        expected_evaluated = forecasts.loc[
            forecasts["actual_available"]
            & forecasts["building_id"].isin(
                threshold_buildings
            )
        ].copy()

        evaluation_identity_match = (
            np.array_equal(
                evaluated["timestamp"].to_numpy(),
                expected_evaluated[
                    "timestamp"
                ].to_numpy(),
            )
            and
            np.array_equal(
                evaluated["building_id"]
                .astype(str).to_numpy(),
                expected_evaluated["building_id"]
                .astype(str).to_numpy(),
            )
        )

        reference_hourly_match = True
        reference_event_match = True

        if not expected_evaluated.empty:

            reference_thresholds = thresholds.loc[
                thresholds["building_id"].isin(
                    expected_evaluated["building_id"]
                ),
                [
                    "building_id",
                    *THRESHOLD_COLUMNS,
                    *THRESHOLD_METADATA_COLUMNS,
                ],
            ].copy()

            with np.errstate(
                divide="ignore",
                invalid="ignore",
            ):

                reference = detect_anomalies(
                    expected_evaluated,
                    reference_thresholds,
                )

            reference["threshold_ratio"] = (
                reference["threshold_ratio"]
                .replace(
                    [np.inf, -np.inf],
                    np.nan,
                )
            )

            reference_hourly_match = (
                evaluation_identity_match

                and all(
                    evaluated[column].tolist()
                    == reference[column].tolist()
                    for column in [
                        "severity",
                        "is_anomaly",
                        "severity_score",
                        "deviation_direction",
                    ]
                )

                and np.allclose(
                    evaluated["threshold_ratio"],
                    reference["threshold_ratio"],
                    equal_nan=True,
                    rtol=1e-9,
                    atol=1e-9,
                )
            )

            reference_candidates = reference.loc[
                reference["is_anomaly"]
            ].copy()

            if not reference_candidates.empty:

                for column in [
                    "building_id",
                    "site_id",
                    "primaryspaceusage",
                    "severity",
                    "deviation_direction",
                    "threshold_source",
                    "calibration_confidence",
                ]:

                    reference_candidates[column] = (
                        reference_candidates[column]
                        .astype(str)
                    )

                reference_candidates[
                    "severity_score"
                ] = reference_candidates[
                    "severity_score"
                ].astype("int8")

                reference_events = (
                    aggregate_anomaly_events(
                        reference_candidates
                    )
                )

                reference_event_match = (
                    frames_equivalent(
                        events[
                            list(
                                reference_events.columns
                            )
                        ],
                        reference_events,
                    )
                )

            else:

                reference_event_match = events.empty

        else:

            reference_hourly_match = evaluated.empty

            reference_event_match = events.empty

        json_encoded = json.dumps(
            summary,
            allow_nan=False,
        )

        json_valid = (
            json.loads(json_encoded) == summary
        )

        severity = hourly["severity_distribution"]

        record_accounting = (
            len(forecasts) == len(anomalies)

            and coverage["evaluated_records"]
            + coverage["unevaluated_records"]
            == len(anomalies)

            and sum(severity.values())
            == len(evaluated)

            and severity["High"]
            + severity["Critical"]
            == len(candidates)
        )

        event_accounting = (
            int(events["anomaly_hours"].sum())
            == len(candidates)

            and events["duration_hours"].eq(
                events["anomaly_hours"]
            ).all()

            and events["anomaly_hours"].eq(
                events["high_hours"]
                + events["critical_hours"]
            ).all()

            and events["event_id"].is_unique
        )

        energy_accounting = (
            np.isclose(
                events[
                    "cumulative_residual_kwh"
                ].sum(),
                candidates["residual_kwh"].sum(),
            )

            and np.isclose(
                events[
                    "cumulative_absolute_deviation_kwh"
                ].sum(),
                candidates[
                    "absolute_residual_kwh"
                ].sum(),
            )
        )

        no_infinite_ratios = (
            not np.isinf(
                anomalies["threshold_ratio"]
                .to_numpy(dtype="float64")
            ).any()

            and not np.isinf(
                events[
                    [
                        "max_threshold_ratio",
                        "mean_threshold_ratio",
                    ]
                ].to_numpy(dtype="float64")
            ).any()
        )

        unevaluated = anomalies.loc[
            ~anomalies["anomaly_evaluated"]
        ]

        undefined_classifications = (
            unevaluated[
                [
                    "severity",
                    "severity_score",
                    "is_anomaly",
                    "deviation_direction",
                ]
            ].isna().all().all()
        )

        expected_rate = (
            len(candidates) / len(evaluated) * 100
            if len(evaluated) > 0
            else None
        )

        actual_rate = hourly["anomaly_rate_pct"]

        rate_correct = (
            actual_rate is None
            if expected_rate is None
            else (
                actual_rate is not None
                and np.isclose(
                    actual_rate,
                    expected_rate,
                )
            )
        )

        row_checks = {
            "record_accounting":
                bool(record_accounting),

            "forecast_input_preserved":
                forecasts.equals(original_forecasts),

            "record_index_preserved":
                anomalies.index.equals(forecasts.index),

            "evaluation_identity_match":
                bool(evaluation_identity_match),

            "reference_hourly_match":
                bool(reference_hourly_match),

            "reference_event_match":
                bool(reference_event_match),

            "event_accounting":
                bool(event_accounting),

            "energy_accounting":
                bool(energy_accounting),

            "event_schema_valid":
                list(events.columns)
                == list(EVENT_OUTPUT_SCHEMA),

            "no_infinite_ratios":
                bool(no_infinite_ratios),

            "unevaluated_classifications_undefined":
                bool(undefined_classifications),

            "anomaly_rate_correct":
                bool(rate_correct),

            "json_compatible":
                bool(json_valid),

            "registry_version_preserved":
                str(metadata["registry_version"])
                == registry_version,

            "actual_eligibility_accounting":
                int(forecasts["actual_available"].sum())
                == quality_summary["valid_actual_records"],

            "no_recalibration":
                threshold_quality[
                    "threshold_recalibration_performed"
                ] is False,

            "no_retraining":
                summary["methodology"][
                    "retraining_performed"
                ] is False,

            "no_confirmed_fault_claims":
                summary["methodology"][
                    "confirmed_fault_detection"
                ] is False,
        }

        result = {
            "site_id": request.site_id,
            "building_id": request.building_id,

            "primaryspaceusage":
                str(row.primaryspaceusage),

            "registry_version": registry_version,

            "start_date": START_DATE.isoformat(),
            "end_date": END_DATE.isoformat(),

            "assessment_status":
                summary["assessment_status"],

            "threshold_available":
                request.building_id
                in threshold_buildings,

            "expected_records":
                coverage["expected_hourly_records"],

            "loaded_records":
                coverage["loaded_hourly_records"],

            "valid_actual_records":
                quality_summary["valid_actual_records"],

            "evaluated_records":
                coverage["evaluated_records"],

            "unevaluated_records":
                coverage["unevaluated_records"],

            "actual_unavailable_records":
                coverage["actual_unavailable_records"],

            "threshold_unavailable_records":
                coverage["threshold_unavailable_records"],

            "missing_hourly_records":
                coverage["missing_hourly_records"],

            "evaluation_coverage_pct":
                coverage["evaluation_coverage_pct"],

            "normal_records": severity["Normal"],
            "warning_records": severity["Warning"],
            "high_records": severity["High"],
            "critical_records": severity["Critical"],

            "anomaly_candidate_records":
                hourly["anomaly_candidate_records"],

            "anomaly_rate_pct":
                hourly["anomaly_rate_pct"],

            "critical_rate_pct":
                hourly["critical_rate_pct"],

            "total_events":
                event_info["total_events"],

            "high_events":
                event_info["high_events"],

            "critical_events":
                event_info["critical_events"],

            "persistent_events":
                event_info["persistent_events"],

            "total_anomaly_hours":
                event_info["total_anomaly_hours"],

            "maximum_event_duration_hours":
                event_info["maximum_event_duration_hours"],

            "potentially_truncated_events":
                event_info["potentially_truncated_events"],

            "total_signed_deviation_kwh":
                hourly["total_signed_deviation_kwh"],

            "total_absolute_deviation_kwh":
                hourly["total_absolute_deviation_kwh"],

            "low_support_critical_threshold_records":
                threshold_quality[
                    "low_support_critical_threshold_records"
                ],

            "undefined_threshold_ratio_records":
                threshold_quality[
                    "undefined_threshold_ratio_records"
                ],

            **row_checks,

            "validation_passed":
                all(row_checks.values()),

            "execution_seconds":
                perf_counter() - building_started,
        }

        results.append(result)

        status = (
            "PASS"
            if result["validation_passed"]
            else "FAIL"
        )

        print(
            f"[{number:02d}/{len(selected)}] "
            f"{status} | "
            f"{request.building_id} | "
            f"Evaluated: {len(evaluated)} | "
            f"Candidates: {len(candidates)} | "
            f"Events: {len(events)}",
            flush=True,
        )

        if not result["validation_passed"]:

            failed = [
                name
                for name, passed
                in row_checks.items()
                if not passed
            ]

            print("FAILED CHECKS:", failed)

    report = pd.DataFrame(results)

    total_evaluated = int(
        report["evaluated_records"].sum()
    )

    total_candidates = int(
        report["anomaly_candidate_records"].sum()
    )

    total_loaded = int(
        report["loaded_records"].sum()
    )

    total_expected = int(
        report["expected_records"].sum()
    )

    pooled_anomaly_rate = (
        total_candidates / total_evaluated * 100
        if total_evaluated > 0
        else None
    )

    checks = {
        "95 buildings validated":
            len(report) == 95,

        "19 sites represented":
            report["site_id"].nunique() == 19,

        "Building identities unique":
            report["building_id"].is_unique,

        "Five buildings per site":
            report.groupby("site_id")
            .size().eq(5).all(),

        "Expected records correct":
            total_expected == 15960,

        "Loaded record count correct":
            total_loaded == 15960,

        "Expected records per building correct":
            report["expected_records"]
            .eq(EXPECTED_RECORDS).all(),

        "Hourly record accounting valid":
            report["record_accounting"].all(),

        "Forecast inputs preserved":
            report["forecast_input_preserved"].all(),

        "Record indices preserved":
            report["record_index_preserved"].all(),

        "Evaluation identities preserved":
            report["evaluation_identity_match"].all(),

        "Original hourly algorithm equivalent":
            report["reference_hourly_match"].all(),

        "Original event algorithm equivalent":
            report["reference_event_match"].all(),

        "Event accounting valid":
            report["event_accounting"].all(),

        "Energy accounting valid":
            report["energy_accounting"].all(),

        "Event schemas valid":
            report["event_schema_valid"].all(),

        "No infinite threshold ratios":
            report["no_infinite_ratios"].all(),

        "Unevaluated classifications undefined":
            report[
                "unevaluated_classifications_undefined"
            ].all(),

        "Anomaly rate denominators correct":
            report["anomaly_rate_correct"].all(),

        "All summaries JSON compatible":
            report["json_compatible"].all(),

        "Registry version preserved":
            report["registry_version_preserved"].all(),

        "Actual eligibility accounting correct":
            report["actual_eligibility_accounting"].all(),

        "Threshold registry unchanged":
            thresholds.equals(original_thresholds),

        "No threshold recalibration":
            report["no_recalibration"].all(),

        "No model retraining":
            report["no_retraining"].all(),

        "No confirmed fault claims":
            report["no_confirmed_fault_claims"].all(),

        "Global evaluation accounting correct":
            total_evaluated
            + report["unevaluated_records"].sum()
            == total_loaded,

        "Global candidate accounting correct":
            report["high_records"].sum()
            + report["critical_records"].sum()
            == total_candidates,

        "Global event hour accounting correct":
            report["total_anomaly_hours"].sum()
            == total_candidates,

        "All building validations passed":
            report["validation_passed"].all(),
    }

    print("\n" + "=" * 70)
    print("REGRESSION VALIDATION CHECKS")
    print("=" * 70)

    for name, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'} | {name}"
        )

    print("\nREGRESSION SUMMARY")

    metrics = {
        "Registry version": registry_version,

        "Validated sites":
            report["site_id"].nunique(),

        "Validated buildings":
            len(report),

        "Building usage categories":
            report["primaryspaceusage"].nunique(),

        "Expected hourly records":
            total_expected,

        "Loaded hourly records":
            total_loaded,

        "Valid actual records":
            int(report["valid_actual_records"].sum()),

        "Evaluated records":
            total_evaluated,

        "Unevaluated records":
            int(report["unevaluated_records"].sum()),

        "Actual unavailable records":
            int(
                report["actual_unavailable_records"].sum()
            ),

        "Threshold unavailable records":
            int(
                report["threshold_unavailable_records"].sum()
            ),

        "Buildings with thresholds":
            int(report["threshold_available"].sum()),

        "Buildings without thresholds":
            int((~report["threshold_available"]).sum()),

        "Normal records":
            int(report["normal_records"].sum()),

        "Warning records":
            int(report["warning_records"].sum()),

        "High records":
            int(report["high_records"].sum()),

        "Critical records":
            int(report["critical_records"].sum()),

        "Anomaly candidate records":
            total_candidates,

        "Pooled anomaly rate pct":
            pooled_anomaly_rate,

        "Total anomaly events":
            int(report["total_events"].sum()),

        "Critical events":
            int(report["critical_events"].sum()),

        "Persistent events":
            int(report["persistent_events"].sum()),

        "Potentially truncated events":
            int(
                report["potentially_truncated_events"].sum()
            ),

        "Total anomaly hours":
            int(report["total_anomaly_hours"].sum()),

        "Total absolute deviation kWh":
            float(
                report[
                    "total_absolute_deviation_kwh"
                ].sum(min_count=1)
            ),

        "Hourly reference equivalence":
            int(report["reference_hourly_match"].sum()),

        "Event reference equivalence":
            int(report["reference_event_match"].sum()),

        "JSON-compatible summaries":
            int(report["json_compatible"].sum()),

        "Successful building validations":
            int(report["validation_passed"].sum()),

        "Execution seconds":
            round(perf_counter() - started, 2),
    }

    for name, value in metrics.items():

        print(f"{name}: {value}")

    print("\nASSESSMENT STATUS DISTRIBUTION")

    print(
        report["assessment_status"]
        .value_counts().to_string()
    )

    print("\n" + "=" * 70)

    print(
        f"TOTAL: {sum(checks.values())}/"
        f"{len(checks)} PASSED"
    )

    assert all(checks.values()), (
        "Anomaly regression validation failed."
    )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report.to_csv(
        REPORT_PATH,
        index=False,
    )

    saved = pd.read_csv(REPORT_PATH)

    assert len(saved) == len(report)

    assert list(saved.columns) == list(report.columns)

    print("\nREPORT SAVED AND VERIFIED")

    print("Path:", REPORT_PATH)

    print("Report shape:", saved.shape)

    print(
        "Report size:",
        round(
            REPORT_PATH.stat().st_size / 1024,
            2,
        ),
        "KiB",
    )

    print("\nANOMALY DETECTION REGRESSION COMPLETE")


if __name__ == "__main__":

    validate_pipeline_anomalies()
