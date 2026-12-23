"""Full-portfolio historical risk regression validation."""

from datetime import date
from time import perf_counter
import json

import pandas as pd

from pipeline.config import (
    PROJECT_ROOT,
    RISK_ASSESSMENT_SCOPE,
)

from pipeline.contracts import PipelineRequest

from pipeline.risk_context import (
    RISK_INDICATORS,
    to_native_scalar,
)

from pipeline.recommendations import (
    split_recommendations,
)

from pipeline.risk_output import (
    initialize_risk_resources,
    generate_risk_output,
)


REPORT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "mlops"
    / "pipeline_risk_validation_v2.csv"
)


def validate_pipeline_risk():

    started = perf_counter()

    inventory, inspection, quality = (
        initialize_risk_resources()
    )

    original_inventory = inventory.copy(deep=True)
    original_inspection = inspection.copy(deep=True)
    original_quality = quality.copy(deep=True)

    inspection_index = inspection.set_index(
        "building_id"
    )

    quality_index = quality.set_index(
        "building_id"
    )

    results = []

    print("=" * 70)
    print("FULL-PORTFOLIO RISK REGRESSION VALIDATION")
    print("=" * 70)

    print("Total buildings:", len(inventory))
    print("Total sites:", inventory["site_id"].nunique())

    print("\nBUILDING VALIDATION STARTED\n")

    for number, (_, row) in enumerate(
        inventory.iterrows(),
        start=1,
    ):

        building_started = perf_counter()

        building_id = str(row["building_id"])
        site_id = str(row["site_id"])

        request = PipelineRequest(
            site_id=site_id,
            building_id=building_id,
            start_date=date(2017, 10, 1),
            end_date=date(2017, 10, 7),
        )

        context, recommendations, summary = (
            generate_risk_output(
                request,
                inventory,
                inspection,
                quality,
            )
        )

        expected_score = to_native_scalar(
            row["composite_risk_score"]
        )

        expected_priority = str(
            row["inspection_priority"]
        )

        expected_status = str(
            row["risk_assessment_status"]
        )

        score_available = expected_score is not None

        in_inspection = (
            building_id in inspection_index.index
        )

        in_quality = (
            building_id in quality_index.index
        )

        expected_position = None
        expected_gap_type = None

        expected_actions = [
            *split_recommendations(
                row["general_inspection_action"]
            ),
            *split_recommendations(
                row["engineering_recommendations"]
            ),
        ]

        if in_inspection:

            plan_row = inspection_index.loc[
                building_id
            ]

            expected_category = (
                "Priority Technical Inspection"
            )

            expected_source = "Inspection Action Plan"

            expected_position = to_native_scalar(
                plan_row["action_plan_position"]
            )

            expected_actions.extend(
                split_recommendations(
                    plan_row["engineering_recommendations"]
                )
            )

        elif in_quality:

            plan_row = quality_index.loc[
                building_id
            ]

            expected_category = "Data Quality Review"

            expected_source = "Data Quality Action Plan"

            expected_gap_type = to_native_scalar(
                plan_row["data_gap_type"]
            )

            expected_actions.extend(
                split_recommendations(
                    plan_row["engineering_recommendations"]
                )
            )

        else:

            expected_category = (
                "Routine Engineering Review"
            )

            expected_source = (
                "Historical Risk Inventory"
            )

        expected_actions = list(
            dict.fromkeys(expected_actions)
        )

        expected_drivers = []

        for position in [
            "primary",
            "secondary",
            "tertiary",
        ]:

            driver = to_native_scalar(
                row[f"{position}_risk_driver"]
            )

            if driver is None or not str(driver).strip():
                continue

            expected_drivers.append({
                "position": position,
                "driver": driver,
                "indicator": to_native_scalar(
                    row[f"{position}_risk_indicator"]
                ),
                "risk_contribution": to_native_scalar(
                    row[f"{position}_risk_contribution"]
                ),
            })

        payload = [
            context,
            recommendations,
            summary,
        ]

        json_valid = (
            json.loads(
                json.dumps(
                    payload,
                    allow_nan=False,
                )
            ) == payload
        )

        actions = recommendations[
            "recommended_actions"
        ]

        row_checks = {
            "identity_match": (
                context["building"]["building_id"]
                == building_id
                and summary["building"]["building_id"]
                == building_id
                and recommendations["building_id"]
                == building_id
                and context["building"]["site_id"]
                == site_id
                and summary["building"]["site_id"]
                == site_id
                and recommendations["site_id"]
                == site_id
            ),

            "composite_score_match": (
                summary["composite_risk_score"]
                == expected_score
                and context["scores"]["composite_risk_score"]
                == expected_score
            ),

            "component_scores_match": all(
                summary[column]
                == to_native_scalar(row[column])
                and context["scores"][column]
                == to_native_scalar(row[column])
                for column in [
                    "structural_risk_score",
                    "operational_risk_score",
                ]
            ),

            "ranking_match": all(
                summary[column]
                == to_native_scalar(row[column])
                and context["ranking"][column]
                == to_native_scalar(row[column])
                for column in [
                    "global_risk_rank",
                    "site_risk_rank",
                    "usage_risk_rank",
                    "risk_percentile",
                ]
            ),

            "assessment_status_match": (
                summary["assessment_status"]
                == expected_status
                and context["assessment"]["assessment_status"]
                == expected_status
                and recommendations["assessment_status"]
                == expected_status
            ),

            "priority_match": (
                summary["inspection_priority"]
                == expected_priority
                and context["assessment"]["inspection_priority"]
                == expected_priority
                and recommendations["inspection_priority"]
                == expected_priority
            ),

            "score_availability_match": (
                summary["risk_score_available"]
                == score_available
            ),

            "historical_indicators_match": all(
                context["historical_indicators"][column]
                == to_native_scalar(row[column])
                for column in RISK_INDICATORS
            ),

            "risk_drivers_match": (
                summary["main_risk_drivers"]
                == expected_drivers
                and context["risk_drivers"]["top_drivers"]
                == expected_drivers
            ),

            "inspection_membership_match": (
                summary["action_plan"][
                    "in_inspection_action_plan"
                ] == in_inspection
            ),

            "quality_membership_match": (
                summary["action_plan"][
                    "in_data_quality_action_plan"
                ] == in_quality
            ),

            "inspection_position_match": (
                summary["action_plan"][
                    "inspection_action_plan_position"
                ] == expected_position
            ),

            "data_gap_type_match": (
                summary["action_plan"]["data_gap_type"]
                == expected_gap_type
            ),

            "action_category_match": (
                summary["action_category"]
                == expected_category
            ),

            "recommendation_source_match": (
                summary["recommendation_source"]
                == expected_source
            ),

            "recommendations_match": (
                actions == expected_actions
            ),

            "recommendation_accounting": (
                len(actions)
                == summary["recommendation_count"]
                == len(set(actions))
                and summary["recommendations_available"]
                == bool(actions)
            ),

            "review_requirements_match": all(
                summary["assessment_quality"][column]
                == to_native_scalar(row[column])
                for column in [
                    "data_review_required",
                    "confidence_review_required",
                    "assessment_limitation",
                ]
            ),

            "assessment_quality_match": all(
                summary["assessment_quality"][column]
                == to_native_scalar(row[column])
                for column in [
                    "normalized_indicator_coverage_pct",
                    "available_risk_weight_pct",
                    "calibration_confidence",
                    "critical_threshold_low_support",
                ]
            ),

            "historical_scope_preserved": (
                summary["assessment_scope"]
                == RISK_ASSESSMENT_SCOPE
                and summary["methodology"][
                    "retrospective_assessment"
                ] is True
                and summary["methodology"][
                    "may_include_data_outside_requested_window"
                ] is True
            ),

            "methodology_preserved": (
                all(
                    summary["methodology"][key] is False
                    for key in [
                        "date_specific_risk_score",
                        "date_specific_recommendations",
                        "risk_score_recalculated",
                        "validated_failure_probability",
                        "confirmed_fault_detection",
                        "new_fault_diagnosis_generated",
                        "automatic_equipment_control",
                        "energy_savings_estimated",
                        "retraining_performed",
                    ]
                )
                and summary["methodology"][
                    "engineering_verification_required"
                ] is True
            ),

            "integrity_validated": all(
                value is True
                for value in summary["integrity"].values()
            ),

            "json_compatible": json_valid,
        }

        result = {
            "building_id": building_id,
            "site_id": site_id,
            "primaryspaceusage": str(
                row["primaryspaceusage"]
            ),
            "assessment_status": expected_status,
            "inspection_priority": expected_priority,
            "composite_risk_score":
                summary["composite_risk_score"],
            "structural_risk_score":
                summary["structural_risk_score"],
            "operational_risk_score":
                summary["operational_risk_score"],
            "risk_score_available": score_available,
            "global_risk_rank":
                summary["global_risk_rank"],
            "action_category":
                summary["action_category"],
            "recommendation_source":
                summary["recommendation_source"],
            "recommendation_count":
                summary["recommendation_count"],
            "in_inspection_action_plan": in_inspection,
            "in_data_quality_action_plan": in_quality,
            "inspection_action_plan_position":
                expected_position,
            **row_checks,
            "validation_passed": all(
                row_checks.values()
            ),
            "execution_seconds":
                perf_counter() - building_started,
        }

        results.append(result)

        if not result["validation_passed"]:

            failed = [
                name
                for name, passed in row_checks.items()
                if not passed
            ]

            print(
                f"FAIL | {building_id} | {failed}",
                flush=True,
            )

        if number % 100 == 0 or number == len(inventory):

            print(
                f"[{number}/{len(inventory)}] "
                f"Buildings processed | "
                f"Elapsed: {perf_counter() - started:.2f}s",
                flush=True,
            )

    report = pd.DataFrame(results)

    checks = {
        "Full inventory validated":
            len(report) == 1578,

        "All 19 sites represented":
            report["site_id"].nunique() == 19,

        "Building identities unique":
            report["building_id"].is_unique,

        "Full inventory membership preserved":
            set(report["building_id"])
            == set(inventory["building_id"]),

        "Scored building count correct":
            report["risk_score_available"].sum()
            == 1277,

        "Unscored building count correct":
            (~report["risk_score_available"]).sum()
            == 301,

        "Assessment distribution preserved":
            report["assessment_status"]
            .value_counts().to_dict()
            == inventory["risk_assessment_status"]
            .value_counts().to_dict(),

        "Priority distribution preserved":
            report["inspection_priority"]
            .value_counts().to_dict()
            == inventory["inspection_priority"]
            .value_counts().to_dict(),

        "Action category distribution correct":
            report["action_category"]
            .value_counts().to_dict() == {
                "Routine Engineering Review": 1021,
                "Data Quality Review": 301,
                "Priority Technical Inspection": 256,
            },

        "Inspection membership count correct":
            report["in_inspection_action_plan"].sum()
            == 256,

        "Quality membership count correct":
            report["in_data_quality_action_plan"].sum()
            == 301,

        "Action plan memberships mutually exclusive":
            not (
                report["in_inspection_action_plan"]
                & report["in_data_quality_action_plan"]
            ).any(),

        "Unscored composite values remain missing":
            report.loc[
                ~report["risk_score_available"],
                "composite_risk_score",
            ].isna().all(),

        "Unscored global ranks remain missing":
            report.loc[
                ~report["risk_score_available"],
                "global_risk_rank",
            ].isna().all(),

        **{
            f"All buildings: {column}":
                report[column].all()
            for column in row_checks
        },

        "Original risk inventory unchanged":
            inventory.equals(original_inventory),

        "Original inspection plan unchanged":
            inspection.equals(original_inspection),

        "Original quality plan unchanged":
            quality.equals(original_quality),

        "All building validations passed":
            report["validation_passed"].all(),
    }

    print("\n" + "=" * 70)
    print("RISK REGRESSION VALIDATION CHECKS")
    print("=" * 70)

    for name, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'} | {name}"
        )

    print("\nREGRESSION SUMMARY")

    print("Validated buildings:", len(report))
    print("Validated sites:", report["site_id"].nunique())

    print(
        "Scored buildings:",
        int(report["risk_score_available"].sum()),
    )

    print(
        "Unscored buildings:",
        int((~report["risk_score_available"]).sum()),
    )

    print(
        "Total recommendation items:",
        int(report["recommendation_count"].sum()),
    )

    print(
        "Buildings with recommendations:",
        int(report["recommendation_count"].gt(0).sum()),
    )

    print(
        "JSON-compatible outputs:",
        int(report["json_compatible"].sum()),
    )

    print(
        "Successful building validations:",
        int(report["validation_passed"].sum()),
    )

    print("\nASSESSMENT STATUS DISTRIBUTION")

    print(
        report["assessment_status"]
        .value_counts().to_string()
    )

    print("\nACTION CATEGORY DISTRIBUTION")

    print(
        report["action_category"]
        .value_counts().to_string()
    )

    print("\nPERFORMANCE SUMMARY")

    print(
        "Mean execution seconds per building:",
        round(report["execution_seconds"].mean(), 4),
    )

    print(
        "P95 execution seconds:",
        round(
            report["execution_seconds"].quantile(0.95),
            4,
        ),
    )

    print(
        "Total execution seconds:",
        round(perf_counter() - started, 2),
    )

    print("\n" + "=" * 70)

    print(
        f"TOTAL: {sum(checks.values())}/"
        f"{len(checks)} PASSED"
    )

    assert all(checks.values()), (
        "Full-portfolio risk regression failed."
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

    assert saved.shape == report.shape

    assert list(saved.columns) == list(report.columns)

    assert saved["building_id"].tolist() == (
        report["building_id"].tolist()
    )

    assert saved["validation_passed"].all()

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

    print("\nRISK INTEGRATION REGRESSION COMPLETE")


if __name__ == "__main__":

    validate_pipeline_risk()
