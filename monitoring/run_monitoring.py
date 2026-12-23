
"""Run memory-efficient historical monitoring across all sites."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from monitoring.metrics import (
    numeric_drift,
    categorical_drift,
    performance_metrics,
    performance_alert,
    MIN_OBSERVATIONS,
)

ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = ROOT / "data/processed/engineered_features"
PREDICTION_DIR = ROOT / "data/processed/anomaly_predictions"
REPORT_DIR = ROOT / "reports/monitoring"

REFERENCE_START = pd.Timestamp("2017-07-01")
REFERENCE_END = pd.Timestamp("2017-10-01")

MONTHS = pd.period_range("2017-10", "2017-12", freq="M")

SAMPLE_LIMIT = 50000
RANDOM_STATE = 42

CALENDAR_FEATURES = {
    "month", "quarter", "year", "day_of_year",
    "month_sin", "month_cos",
}

IDENTITY_FEATURES = {
    "building_id", "site_id", "primaryspaceusage",
    "sub_primaryspaceusage", "sqm", "log_sqm",
}


def period_mask(df, start, end):
    return (
        (df["timestamp"] >= start)
        & (df["timestamp"] < end)
    )


def sample_frame(df):
    if len(df) <= SAMPLE_LIMIT:
        return df

    return df.sample(
        n=SAMPLE_LIMIT,
        random_state=RANDOM_STATE,
    )


def quality_metrics(df):
    target = df["electricity_kwh"].to_numpy(dtype=float)

    missing = np.isnan(target)
    invalid = np.isinf(target) | (target < 0)

    imputed = (
        df["electricity_imputed_flag"]
        .fillna(False).to_numpy(dtype=bool)
    )

    missing_timestamp = (
        df["missing_timestamp_flag"]
        .fillna(False).to_numpy(dtype=bool)
    )

    excluded = missing | invalid | imputed | missing_timestamp
    n = len(df)

    result = {
        "records": n,
        "missing_target_records": int(missing.sum()),
        "invalid_target_records": int(invalid.sum()),
        "imputed_target_records": int(imputed.sum()),
        "missing_timestamp_records": int(missing_timestamp.sum()),
        "excluded_records": int(excluded.sum()),
        "valid_records": int((~excluded).sum()),
        "excluded_pct": (
            float(100 * excluded.mean()) if n else np.nan
        ),
    }

    return result


def quality_alert(reference, current):
    if min(reference["records"], current["records"]) < MIN_OBSERVATIONS:
        return np.nan, "Insufficient Data"

    change = current["excluded_pct"] - reference["excluded_pct"]

    status = (
        "Critical" if change >= 10
        else "Warning" if change >= 5
        else "Normal"
    )

    return float(change), status


def feature_group(feature):
    if feature in CALENDAR_FEATURES:
        return "Calendar"
    if feature in IDENTITY_FEATURES:
        return "Building Context"
    if feature.startswith(("lag_", "rolling_", "intensity_")):
        return "Consumption History"
    return "Temporal"


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    config = json.loads(
        (ROOT / "models/forecasting/model_feature_config.json")
        .read_text()
    )

    features = config["feature_order"]
    numeric = config["numerical_features"]
    categorical = config["categorical_features"]

    assert len(features) == 47
    assert len(numeric) == 43
    assert len(categorical) == 4
    assert len(set(features)) == 47
    assert set(features) == set(numeric) | set(categorical)

    files = sorted(FEATURE_DIR.glob("*.parquet"))

    assert len(files) == 19

    assert {p.stem for p in files} == {
        p.stem for p in PREDICTION_DIR.glob("*.parquet")
    }

    columns = list(dict.fromkeys([
        "timestamp",
        "electricity_kwh",
        "electricity_imputed_flag",
        "missing_timestamp_flag",
        *features,
    ]))

    quality_rows = []
    drift_rows = []
    performance_rows = []
    reference_rows = []

    for file in files:
        site = file.stem

        schema = pq.ParquetFile(file).schema_arrow
        assert set(columns).issubset(schema.names), site

        df = pd.read_parquet(
            file,
            columns=columns,
            filters=[
                ("timestamp", ">=", REFERENCE_START),
                ("timestamp", "<", pd.Timestamp("2018-01-01")),
            ],
        )

        assert df["timestamp"].notna().all(), site
        assert df["site_id"].astype(str).eq(site).all(), site

        reference = df.loc[
            period_mask(df, REFERENCE_START, REFERENCE_END)
        ]

        reference_quality = quality_metrics(reference)
        reference_sample = sample_frame(reference)

        predictions = pd.read_parquet(
            PREDICTION_DIR / file.name,
            columns=[
                "timestamp", "building_id", "site_id",
                "split", "actual_kwh", "predicted_kwh",
            ],
        )

        assert predictions["site_id"].astype(str).eq(site).all()
        assert not predictions.duplicated(
            ["building_id", "timestamp"]
        ).any()

        ref_predictions = predictions.loc[
            predictions["split"].eq("validation")
            & period_mask(
                predictions, REFERENCE_START, REFERENCE_END
            )
        ]

        reference_perf = performance_metrics(
            ref_predictions["actual_kwh"],
            ref_predictions["predicted_kwh"],
        )

        reference_rows.append({
            "site_id": site,
            "period": "2017-07_to_2017-09",
            **reference_perf,
            "feature_records": len(reference),
            "feature_sample_records": len(reference_sample),
            "excluded_pct": reference_quality["excluded_pct"],
        })

        for month in MONTHS:
            start = month.start_time
            end = (month + 1).start_time

            current = df.loc[period_mask(df, start, end)]
            current_sample = sample_frame(current)

            current_quality = quality_metrics(current)

            change, status = quality_alert(
                reference_quality, current_quality
            )

            quality_rows.append({
                "site_id": site,
                "month": str(month),
                **current_quality,
                "reference_excluded_pct": (
                    reference_quality["excluded_pct"]
                ),
                "excluded_change_pp": change,
                "status": status,
            })

            for feature in features:
                group = feature_group(feature)

                if feature in numeric:
                    result = numeric_drift(
                        reference_sample[feature],
                        current_sample[feature],
                    )
                    kind = "Numerical"

                else:
                    result = categorical_drift(
                        reference_sample[feature],
                        current_sample[feature],
                    )
                    kind = "Categorical"

                drift_rows.append({
                    "site_id": site,
                    "month": str(month),
                    "feature": feature,
                    "feature_type": kind,
                    "feature_group": group,
                    "calendar_context_required": (
                        group == "Calendar"
                    ),
                    **result,
                })

            current_predictions = predictions.loc[
                predictions["split"].eq("test")
                & period_mask(predictions, start, end)
            ]

            perf = performance_metrics(
                current_predictions["actual_kwh"],
                current_predictions["predicted_kwh"],
            )

            change, status = performance_alert(
                reference_perf["mae"],
                perf["mae"],
                min(
                    reference_perf["evaluated_records"],
                    perf["evaluated_records"],
                ),
            )

            performance_rows.append({
                "site_id": site,
                "month": str(month),
                **perf,
                "reference_mae": reference_perf["mae"],
                "reference_rmse": reference_perf["rmse"],
                "mae_change_pct": change,
                "status": status,
            })

        print(
            f"PASS | {site:10s} | "
            f"Feature records: {len(df):,} | "
            f"Prediction records: {len(predictions):,}",
            flush=True,
        )

        del df, reference, reference_sample
        del current, current_sample, predictions
        del ref_predictions, current_predictions

    quality = pd.DataFrame(quality_rows)
    drift = pd.DataFrame(drift_rows)
    performance = pd.DataFrame(performance_rows)
    reference = pd.DataFrame(reference_rows)

    alerts = []

    for name, frame in [
        ("Data Quality", quality),
        ("Feature Drift", drift),
        ("Model Performance", performance),
    ]:
        selected = frame.loc[
            frame["status"].isin(["Warning", "Critical"])
        ]

        for row in selected.to_dict("records"):
            calendar = row.get(
                "calendar_context_required", False
            )

            alerts.append({
                "site_id": row["site_id"],
                "month": row["month"],
                "monitoring_type": name,
                "feature": row.get("feature", ""),
                "severity": row["status"],
                "calendar_context_required": calendar,
                "recommended_action": (
                    "Review expected calendar shift"
                    if calendar
                    else "Investigate data and operating context"
                ),
                "automatic_retraining": False,
            })

    alerts = pd.DataFrame(alerts, columns=[
        "site_id", "month", "monitoring_type",
        "feature", "severity", "calendar_context_required",
        "recommended_action", "automatic_retraining",
    ])

    portfolio_rows = []

    for month, group in performance.groupby("month"):
        n = int(group["evaluated_records"].sum())

        portfolio_rows.append({
            "month": month,
            "evaluated_records": n,
            "mae": (
                group["absolute_error_sum"].sum() / n
                if n else np.nan
            ),
            "rmse": (
                np.sqrt(group["squared_error_sum"].sum() / n)
                if n else np.nan
            ),
            "bias": (
                group["residual_sum"].sum() / n
                if n else np.nan
            ),
        })

    portfolio = pd.DataFrame(portfolio_rows)

    checks = {
        "sites_19": len(reference) == 19,
        "quality_windows_57": len(quality) == 57,
        "performance_windows_57": len(performance) == 57,
        "feature_drift_records_2679": len(drift) == 2679,
        "portfolio_months_3": len(portfolio) == 3,
        "unique_quality_windows": not quality.duplicated(
            ["site_id", "month"]
        ).any(),
        "unique_performance_windows": not performance.duplicated(
            ["site_id", "month"]
        ).any(),
        "unique_drift_records": not drift.duplicated(
            ["site_id", "month", "feature"]
        ).any(),
        "quality_record_accounting": (
            quality["valid_records"]
            + quality["excluded_records"]
            == quality["records"]
        ).all(),
        "performance_record_accounting": (
            performance["evaluated_records"]
            + performance["excluded_records"]
            == performance["records"]
        ).all(),
        "nonnegative_mae": (
            performance["mae"].dropna() >= 0
        ).all(),
        "nonnegative_rmse": (
            performance["rmse"].dropna() >= 0
        ).all(),
        "psi_nonnegative": (
            drift["psi"].dropna() >= -1e-10
        ).all(),
        "ks_bounds": drift["ks_statistic"].dropna()
            .between(0, 1).all(),
        "js_bounds": drift["js_divergence"].dropna()
            .between(0, 1).all(),
        "sample_limit_respected": (
            drift["reference_count"] <= SAMPLE_LIMIT
        ).all() and (
            drift["current_count"] <= SAMPLE_LIMIT
        ).all(),
        "empty_windows_not_normal": (
            performance.loc[
                performance["evaluated_records"] == 0,
                "status"
            ] == "Insufficient Data"
        ).all(),
        "no_automatic_retraining": (
            ~alerts["automatic_retraining"].astype(bool)
        ).all(),
        "calendar_context_preserved": (
            drift.loc[
                drift["feature_group"] == "Calendar",
                "calendar_context_required"
            ]
        ).all(),
        "crow_december_insufficient": (
            performance.loc[
                performance["site_id"].eq("Crow")
                & performance["month"].eq("2017-12"),
                "status"
            ].eq("Insufficient Data").all()
        ),
    }

    checks = {key: bool(value) for key, value in checks.items()}

    print("\n===== MONITORING VALIDATION =====")

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    assert all(checks.values()), checks

    exports = {
        "reference_baseline.csv": reference,
        "data_quality_monitoring.csv": quality,
        "feature_drift_monitoring.csv": drift,
        "model_performance_monitoring.csv": performance,
        "portfolio_monthly_performance.csv": portfolio,
        "monitoring_alerts.csv": alerts,
    }

    for filename, frame in exports.items():
        frame.to_csv(
            REPORT_DIR / filename,
            index=False,
            lineterminator="\n",
        )

    metadata = {
        "model_name": config["model_name"],
        "model_version": config["model_version"],
        "execution_mode": "Historical Monitoring",
        "reference_period": "2017-07-01 to 2017-09-30",
        "monitoring_period": "2017-10-01 to 2017-12-31",
        "sites": 19,
        "features": 47,
        "sample_limit_per_site_period": SAMPLE_LIMIT,
        "random_state": RANDOM_STATE,
        "minimum_observations": MIN_OBSERVATIONS,
        "psi_warning": 0.10,
        "psi_critical": 0.25,
        "js_warning": 0.10,
        "js_critical": 0.20,
        "mae_increase_warning_pct": 20,
        "mae_increase_critical_pct": 50,
        "quality_increase_warning_pp": 5,
        "quality_increase_critical_pp": 10,
        "prediction_source": "Existing anomaly prediction artifacts",
        "bias_definition": "Actual minus predicted",
        "live_monitoring": False,
        "automatic_retraining": False,
        "production_thresholds_validated": False,
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "checks": checks,
    }

    (REPORT_DIR / "monitoring_validation.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    )

    print("\n===== PORTFOLIO MONTHLY PERFORMANCE =====")
    print(portfolio.to_string(index=False))

    print("\n===== DATA QUALITY STATUS =====")
    print(quality["status"].value_counts().to_string())

    print("\n===== FEATURE DRIFT STATUS =====")
    print(drift["status"].value_counts().to_string())

    print("\n===== MODEL PERFORMANCE STATUS =====")
    print(performance["status"].value_counts().to_string())

    print("\n===== MONITORING ALERTS =====")
    print(alerts.groupby(
        ["monitoring_type", "severity"]
    ).size().to_string())

    print(f"\nValidation: {sum(checks.values())}/{len(checks)}")
    print("HISTORICAL MONITORING COMPLETED")


if __name__ == "__main__":
    main()
