"""Edge case and failure handling validation."""

from datetime import date, datetime
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import json

import numpy as np
import pandas as pd

from pipeline.contracts import PipelineRequest

from pipeline.orchestrator import (
    EnergyInferencePipeline,
)

from pipeline.serialization import (
    serialize_pipeline_result,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "mlops"
    / "pipeline_edge_case_validation_v2.csv"
)


def validate_edge_cases():
    """Validate boundary conditions and controlled failures."""

    print("=" * 70)
    print("EDGE CASE AND FAILURE HANDLING VALIDATION")
    print("=" * 70)

    pipeline = EnergyInferencePipeline()

    model_identity = id(pipeline.model)

    inventory = pipeline.risk_inventory.copy(deep=True)

    thresholds = pipeline.thresholds.copy(deep=True)

    inspection = pipeline.inspection_plan.copy(deep=True)

    quality_plan = pipeline.data_quality_plan.copy(deep=True)

    checks = {}

    rows = []

    def record(category, name, passed, detail=""):

        passed = bool(passed)

        checks[name] = passed

        rows.append({
            "category": category,
            "test_name": name,
            "validation_passed": passed,
            "detail": detail,
        })

        print(
            f"{'PASS' if passed else 'FAIL'} | {name}",
            flush=True,
        )

    def make_request(**changes):

        values = {
            "site_id": "Lamb",
            "building_id": "Lamb_assembly_Tasha",
            "start_date": date(2017, 10, 1),
            "end_date": date(2017, 10, 7),
        }

        values.update(changes)

        return PipelineRequest(**values)

    valid_request = make_request()

    print("\n1. INVALID REQUEST SCENARIOS")

    invalid_requests = {
        "Null request rejected":
            None,

        "Dictionary request rejected":
            {},

        "Empty site rejected":
            make_request(site_id=""),

        "Empty building rejected":
            make_request(building_id=""),

        "Whitespace site rejected":
            make_request(site_id=" "),

        "Whitespace building rejected":
            make_request(building_id=" "),

        "Numeric site rejected":
            make_request(site_id=123),

        "Numeric building rejected":
            make_request(building_id=123),

        "Unsafe site path rejected":
            make_request(site_id="../Lamb"),

        "Unsafe building path rejected":
            make_request(building_id="../Tasha"),

        "Unknown site rejected":
            make_request(site_id="UnknownSite"),

        "Unknown building rejected":
            make_request(building_id="UnknownBuilding"),

        "Building site mismatch rejected":
            make_request(site_id="Bobcat"),

        "Reversed dates rejected":
            make_request(
                start_date=date(2017, 10, 8)
            ),

        "Pre-test date rejected":
            make_request(
                start_date=date(2017, 9, 30)
            ),

        "Post-test date rejected":
            make_request(
                end_date=date(2018, 1, 1)
            ),

        "String start date rejected":
            make_request(
                start_date="2017-10-01"
            ),

        "String end date rejected":
            make_request(
                end_date="2017-10-07"
            ),

        "Datetime start rejected":
            make_request(
                start_date=datetime(2017, 10, 1)
            ),

        "Missing start date rejected":
            make_request(start_date=None),
    }

    for name, request in invalid_requests.items():

        try:

            pipeline.run(request)

        except (ValueError, TypeError) as error:

            record(
                "Invalid Request",
                name,
                True,
                type(error).__name__,
            )

        except Exception as error:

            record(
                "Invalid Request",
                name,
                False,
                f"Unexpected {type(error).__name__}: {error}",
            )

        else:

            record(
                "Invalid Request",
                name,
                False,
                "Invalid request returned a result.",
            )


    print("\n2. DATE BOUNDARY SCENARIOS")

    boundary_scenarios = {
        "First test day": (
            make_request(
                end_date=date(2017, 10, 1)
            ),
            24,
        ),

        "Last test day": (
            make_request(
                start_date=date(2017, 12, 31),
                end_date=date(2017, 12, 31),
            ),
            24,
        ),

        "Month boundary": (
            make_request(
                start_date=date(2017, 10, 31),
                end_date=date(2017, 11, 1),
            ),
            48,
        ),

        "Complete test window": (
            make_request(
                end_date=date(2017, 12, 31)
            ),
            2208,
        ),
    }

    for name, (request, expected) in (
        boundary_scenarios.items()
    ):

        result = pipeline.run(request)

        timestamps = result.forecast_results[
            "timestamp"
        ]

        record(
            "Date Boundary",
            f"{name} | Record count",
            len(timestamps) == expected,
        )

        record(
            "Date Boundary",
            f"{name} | Start boundary",
            timestamps.min()
            == pd.Timestamp(request.start_date),
        )

        record(
            "Date Boundary",
            f"{name} | End boundary",
            timestamps.max()
            == (
                pd.Timestamp(request.end_date)
                + pd.Timedelta(hours=23)
            ),
        )

        record(
            "Date Boundary",
            f"{name} | Unique chronological timestamps",
            timestamps.is_unique
            and timestamps.is_monotonic_increasing,
        )

        record(
            "Date Boundary",
            f"{name} | Automatic validation",
            result.execution_summary[
                "result_validation"
            ]["validation_passed"] is True,
        )


    print("\n3. MISSING ACTUAL CONSUMPTION")

    missing_request = make_request(
        site_id="Bobcat",
        building_id="Bobcat_education_Barbra",
    )

    missing = pipeline.run(missing_request)

    forecasts = missing.forecast_results

    anomalies = missing.anomaly_results

    metrics = missing.execution_summary[
        "forecast_metrics"
    ]

    payload = serialize_pipeline_result(
        missing,
        missing_request,
    )

    missing_checks = {
        "Missing actual records retained":
            len(forecasts) == 168,

        "All actual records unavailable":
            not forecasts["actual_available"].any(),

        "Unavailable actual values masked":
            forecasts["actual_kwh"].isna().all(),

        "Unavailable residuals masked":
            forecasts["residual_kwh"].isna().all(),

        "Forecasts still generated":
            np.isfinite(
                forecasts["predicted_kwh"]
            ).all(),

        "No forecast evaluation without actuals":
            metrics["evaluated_records"] == 0,

        "MAE unavailable without actuals":
            metrics["mae_kwh"] is None,

        "RMSE unavailable without actuals":
            metrics["rmse_kwh"] is None,

        "No anomaly evaluation without actuals":
            not anomalies["anomaly_evaluated"].any(),

        "Unevaluated severity remains missing":
            anomalies["severity"].isna().all(),

        "Unevaluated anomaly flag remains missing":
            anomalies["is_anomaly"].isna().all(),

        "No unsupported anomaly events":
            missing.anomaly_events.empty,

        "Missing actual values serialized as null":
            all(
                row["actual_kwh"] is None
                for row in payload[
                    "forecast_results"
                ]["records"]
            ),

        "Missing anomaly flags serialized as null":
            all(
                row["is_anomaly"] is None
                for row in payload[
                    "anomaly_results"
                ]["records"]
            ),

        "Missing-data result remains strict JSON":
            json.loads(
                json.dumps(
                    payload,
                    allow_nan=False,
                )
            ) == payload,
    }

    for name, passed in missing_checks.items():

        record("Missing Actual Data", name, passed)


    print("\n4. CONTROLLED COMPONENT FAILURES")

    failure_scenarios = {
        "Historical data loading failure":
            "load_historical_data",

        "Data quality assessment failure":
            "assess_data_quality",

        "Forecast generation failure":
            "generate_forecasts",

        "Forecast output assembly failure":
            "build_forecast_output",

        "Forecast evaluation failure":
            "calculate_forecast_metrics",

        "Anomaly detection failure":
            "generate_anomaly_output",

        "Historical risk integration failure":
            "generate_risk_output",

        "Final result validation failure":
            "validate_pipeline_result",
    }

    for name, target in failure_scenarios.items():

        message = f"Simulated failure: {target}"

        propagated = False

        with patch(
            f"pipeline.orchestrator.{target}",
            side_effect=RuntimeError(message),
        ) as mocked:

            try:

                pipeline.run(valid_request)

            except RuntimeError as error:

                propagated = str(error) == message

            record(
                "Controlled Failure",
                f"{name} | Failure propagated",
                propagated,
            )

            record(
                "Controlled Failure",
                f"{name} | Component invoked",
                mocked.call_count == 1,
            )

        recovered = pipeline.run(valid_request)

        record(
            "Controlled Failure",
            f"{name} | Pipeline recovery",
            recovered.execution_summary[
                "result_validation"
            ]["validation_passed"] is True,
        )


    print("\n5. RESOURCE INITIALIZATION FAILURES")

    initialization_targets = [
        "initialize_forecaster",
        "initialize_threshold_registry",
        "initialize_risk_resources",
    ]

    for target in initialization_targets:

        message = f"Simulated initialization failure: {target}"

        propagated = False

        with patch(
            f"pipeline.orchestrator.{target}",
            side_effect=RuntimeError(message),
        ) as mocked:

            try:

                EnergyInferencePipeline()

            except RuntimeError as error:

                propagated = str(error) == message

            record(
                "Initialization Failure",
                f"{target} | Failure propagated",
                propagated,
            )

            record(
                "Initialization Failure",
                f"{target} | Component invoked",
                mocked.call_count == 1,
            )


    print("\n6. REPEATED EXECUTION AND STATE INTEGRITY")

    first = pipeline.run(valid_request)

    second = pipeline.run(valid_request)

    state_checks = {
        "Repeated forecasts deterministic":
            first.forecast_results.equals(
                second.forecast_results
            ),

        "Repeated anomalies deterministic":
            first.anomaly_results.equals(
                second.anomaly_results
            ),

        "Repeated events deterministic":
            first.anomaly_events.equals(
                second.anomaly_events
            ),

        "Repeated historical risk deterministic":
            first.historical_risk_context
            == second.historical_risk_context,

        "Repeated recommendations deterministic":
            first.inspection_recommendations
            == second.inspection_recommendations,

        "Risk inventory unchanged":
            pipeline.risk_inventory.equals(
                inventory
            ),

        "Threshold registry unchanged":
            pipeline.thresholds.equals(
                thresholds
            ),

        "Inspection plan unchanged":
            pipeline.inspection_plan.equals(
                inspection
            ),

        "Data quality plan unchanged":
            pipeline.data_quality_plan.equals(
                quality_plan
            ),

        "Model instance unchanged":
            id(pipeline.model) == model_identity,

        "Pipeline operational after failure tests":
            second.execution_summary[
                "execution_status"
            ] == "Completed",

        "Final result validation passed":
            second.execution_summary[
                "result_validation"
            ]["validation_passed"] is True,
    }

    for name, passed in state_checks.items():

        record("State Integrity", name, passed)


    print("\n7. INVALID RESULT SERIALIZATION")

    corrupted = deepcopy(first)

    corrupted.execution_summary[
        "loaded_records"
    ] += 1

    rejected = False

    try:

        serialize_pipeline_result(
            corrupted,
            valid_request,
        )

    except (ValueError, TypeError, RuntimeError):

        rejected = True

    record(
        "Serialization Failure",
        "Corrupted record accounting rejected",
        rejected,
    )

    corrupted = deepcopy(first)

    corrupted.execution_summary[
        "invalid_metadata"
    ] = float("inf")

    rejected = False

    try:

        serialize_pipeline_result(
            corrupted,
            valid_request,
        )

    except (ValueError, TypeError, RuntimeError):

        rejected = True

    record(
        "Serialization Failure",
        "Nonfinite metadata rejected",
        rejected,
    )


    report = pd.DataFrame(rows)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    reloaded = pd.read_csv(
        OUTPUT_PATH,
        keep_default_na=False,
    )

    report_checks = {
        "Edge case report saved":
            OUTPUT_PATH.is_file(),

        "Report shape preserved":
            reloaded.shape == report.shape,

        "Report columns preserved":
            reloaded.columns.tolist()
            == report.columns.tolist(),

        "Test identities unique":
            report["test_name"].is_unique,

        "Report values preserved":
            reloaded.equals(report),
    }

    checks.update(report_checks)

    print("\nREPORT VALIDATION")

    for name, passed in report_checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'} | {name}"
        )

    print("\nCATEGORY SUMMARY")

    summary = report.groupby("category")[
        "validation_passed"
    ].agg(["sum", "count"])

    print(summary.to_string())

    print("\nREPORT SUMMARY")

    print("Path:", OUTPUT_PATH.resolve())
    print("Report shape:", report.shape)

    print(
        "Report size:",
        round(
            OUTPUT_PATH.stat().st_size / 1024,
            2,
        ),
        "KiB",
    )

    print("\n" + "=" * 70)

    print(
        f"TOTAL: {sum(checks.values())}/"
        f"{len(checks)} PASSED"
    )

    assert all(checks.values()), (
        "Edge case validation failed."
    )

    print("EDGE CASE AND FAILURE HANDLING COMPLETE")

    return report


if __name__ == "__main__":

    validate_edge_cases()
