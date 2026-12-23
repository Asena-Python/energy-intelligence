
import json
import time
import statistics
from pathlib import Path

import requests

checks = {}

def check(name, condition):
    checks[name] = bool(condition)
    print(f"{'PASS' if condition else 'FAIL'} | {name}")

api = "http://127.0.0.1:8000"
mlflow = "http://127.0.0.1:5000"
dashboard = "http://127.0.0.1:8501"

print("\n===== SERVICE INTEGRATION =====")

endpoints = {
    "mlflow_health": f"{mlflow}/health",
    "dashboard_health": f"{dashboard}/_stcore/health",
    "dashboard_page": dashboard,
    "api_root": f"{api}/",
    "api_health": f"{api}/health",
    "api_readiness": f"{api}/ready",
    "api_documentation": f"{api}/docs",
    "api_openapi": f"{api}/openapi.json",
    "api_model_info": f"{api}/api/v1/model/info",
    "api_pipeline_info": f"{api}/api/v1/pipeline/info",
}

for name, url in endpoints.items():
    response = requests.get(url, timeout=30)
    check(name, response.status_code == 200)

print("\n===== MODEL REGISTRY =====")

from mlflow import MlflowClient

client = MlflowClient(tracking_uri=mlflow, registry_uri=mlflow)

model = client.get_model_version_by_alias(
    "EnergyIntelligenceForecasting",
    "champion",
)

check("champion_version_2", str(model.version) == "2")
check("registered_model_ready", model.status == "READY")

print("\n===== REAL CONTAINER INFERENCE =====")

payload = {
    "site_id": "Lamb",
    "building_id": "Lamb_assembly_Tasha",
    "start_date": "2017-10-01",
    "end_date": "2017-10-07",
}

url = f"{api}/api/v1/inference"

response = requests.post(url, json=payload, timeout=120)
check("inference_http_status", response.status_code == 200)
response.raise_for_status()

result = response.json()

expected_fields = {
    "request_metadata",
    "model_metadata",
    "data_quality_summary",
    "forecast_results",
    "anomaly_results",
    "anomaly_events",
    "historical_risk_context",
    "inspection_recommendations",
    "execution_summary",
}

check("result_contract", set(result) == expected_fields)

forecast = result["forecast_results"]
anomaly = result["anomaly_results"]
summary = result["execution_summary"]

check("forecast_168_hours", forecast["record_count"] == 168)
check("anomaly_168_hours", anomaly["record_count"] == 168)
check("forecast_records_preserved", len(forecast["records"]) == 168)
check("anomaly_records_preserved", len(anomaly["records"]) == 168)
check("pipeline_completed", summary["execution_status"] == "Completed")
check("no_records_dropped", summary["records_dropped"] == 0)
check("eight_pipeline_stages", summary["completed_stages"] == 8)
check("pipeline_integrity", all(summary["integrity"].values()))

check(
    "nonnegative_predictions",
    all(row["predicted_kwh"] >= 0 for row in forecast["records"]),
)

json.dumps(result, allow_nan=False)
check("strict_json_serialization", True)

print("\n===== ERROR HANDLING =====")

invalid = dict(payload, end_date="2018-01-01")

response = requests.post(url, json=invalid, timeout=30)
check("invalid_date_rejected", response.status_code == 422)

response = requests.post(url, json=payload, timeout=120)
check("service_recovery", response.status_code == 200)

print("\n===== CONTAINER PERFORMANCE =====")

scenarios = [
    ("1_day", "2017-10-01", 24),
    ("7_days", "2017-10-07", 168),
    ("30_days", "2017-10-30", 720),
    ("60_days", "2017-11-29", 1440),
    ("92_days", "2017-12-31", 2208),
]

performance = []

for name, end_date, expected_hours in scenarios:
    request = dict(payload, end_date=end_date)

    warmup = requests.post(url, json=request, timeout=120)
    warmup.raise_for_status()

    durations = []
    sizes = []

    for _ in range(5):
        start = time.perf_counter()

        response = requests.post(
            url, json=request, timeout=120
        )

        elapsed = time.perf_counter() - start

        response.raise_for_status()
        output = response.json()

        assert output["forecast_results"]["record_count"] == expected_hours
        assert output["anomaly_results"]["record_count"] == expected_hours

        durations.append(elapsed)
        sizes.append(len(response.content) / 1024)

    ordered = sorted(durations)
    position = 0.95 * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)

    p95 = ordered[lower] + (
        ordered[upper] - ordered[lower]
    ) * (position - lower)

    row = {
        "scenario": name,
        "hourly_records": expected_hours,
        "repetitions": 5,
        "mean_seconds": round(statistics.mean(durations), 6),
        "p95_seconds": round(p95, 6),
        "max_seconds": round(max(durations), 6),
        "mean_response_kib": round(statistics.mean(sizes), 4),
    }

    performance.append(row)

    print(
        f"{name:10} | "
        f"{expected_hours:4} hours | "
        f"Mean: {row['mean_seconds']:.4f}s | "
        f"P95: {row['p95_seconds']:.4f}s"
    )

    check(f"performance_{name}", len(durations) == 5)

print("\n===== EXPORT =====")

import pandas as pd

report_dir = Path("reports/mlops")
report_dir.mkdir(parents=True, exist_ok=True)

pd.DataFrame(performance).to_csv(
    report_dir / "docker_performance_summary.csv",
    index=False,
    lineterminator="\n",
)

report = {
    "total_checks": len(checks),
    "passed_checks": sum(checks.values()),
    "failed_checks": len(checks) - sum(checks.values()),
    "checks": checks,
    "performance_scenarios": len(performance),
    "measured_requests": 25,
    "warmup_requests": 5,
    "execution_environment": "Local Docker Compose",
    "production_deployed": False,
}

(report_dir / "docker_runtime_validation.json").write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

print("\n===== FINAL VALIDATION =====")
print(f"Checks: {sum(checks.values())}/{len(checks)}")

assert all(checks.values()), "Runtime validation failed."

print("DOCKER INTEGRATION AND PERFORMANCE TESTS PASSED")
