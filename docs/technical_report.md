# Energy Intelligence — Final Technical Report

## 1. Executive Summary

The project combines engineering expertise and machine
learning to support building energy inspection decisions.

It transforms historical electricity consumption data into
forecasts, anomaly indicators, relative risk scores and
prioritized inspection recommendations.

## 2. Data Preparation

The BDG2 dataset was processed into 19 site-level
Parquet datasets covering 1,578 buildings and
27,684,432 hourly records.

Data preparation addressed missing observations,
metadata integration and temporal consistency.

## 3. Exploratory Data Analysis

Consumption profiles, building usage categories,
base-load behavior, peak demand and energy intensity
were investigated to identify inspection indicators.

## 4. Feature Engineering

49 engineered features were developed.

The final forecasting model uses 47 inputs:
43 numerical and 4 categorical features.

Features include temporal variables, building metadata,
historical lags, rolling statistics and consumption
intensity indicators.

Weather features were excluded from the final model
because future weather availability was not guaranteed.

## 5. Forecasting

The selected model is optimized LightGBM.

Forecast horizon: one hour.

Chronological split:

- Training: before July 2017
- Validation: July–September 2017
- Testing: October–December 2017

| Model | MAE (kWh) | RMSE (kWh) |
|---|---:|---:|
| Seasonal Naive 24h | 13.5747 | 84.8707 |
| Seasonal Naive 168h | 16.6178 | 95.2145 |
| Initial LightGBM | 6.9495 | 61.9056 |
| Optimized LightGBM | 6.2145 | 61.6481 |

The selected model reduced MAE by 54.22% relative
to the 24-hour seasonal naive baseline.

The median building-level MASE was 0.3894.

Training used a memory-efficient sampled dataset.
The reported test comparison uses common eligible records.

## 6. Anomaly Detection

Forecast residuals were evaluated using calibrated
historical thresholds.

- Evaluated observations: 3,345,262
- Anomaly candidates: 80,004
- High severity: 39,601
- Critical severity: 40,403
- Anomaly events: 55,137
- Persistent events lasting at least 24 hours: 21

Anomalies indicate deviations requiring investigation,
not confirmed technical failures.

## 7. Risk Scoring

Seven structural and operational indicators were combined
into a relative building risk score.

Structural weight: 40%.
Operational weight: 60%.

| Priority | Buildings |
|---|---:|
| Low | 638 |
| Moderate | 383 |
| High | 192 |
| Critical | 64 |
| Unscored | 301 |

The highest historical risk score was approximately
65.99 for Lamb_assembly_Tasha.

Risk drivers and inspection recommendations support
engineering review and resource allocation.

## 8. Application and MLOps

The system includes:

- Six-page Streamlit dashboard
- Automated historical inference pipeline
- FastAPI service
- MLflow model registry
- Docker Compose deployment
- GitHub Actions CI
- Automated tests and historical monitoring

The final independent test suite passed 1,554 tests.
Combined Pipeline and API coverage reached 99.70%.

This coverage does not represent the entire repository.

## 9. Historical Monitoring

Reference period: July–September 2017.
Monitoring period: October–December 2017.

- 2,679 feature drift evaluations
- 712 monitoring alerts
- 501 critical alerts
- 211 warning alerts
- 285 calendar-related alerts
- Four critical model performance windows

Bull exhibited a substantial November error increase.
Lamb exhibited persistent relative MAE increases.
Crow had complete target exclusion in December.

Monitoring thresholds are initial engineering heuristics.
Calendar drift does not independently establish
model deterioration.

## 10. Deployment

The application was deployed locally using Docker Compose.

Streamlit, FastAPI and MLflow were validated through
local service health and HTTP endpoint checks.

No additional cloud hosting cost was incurred.

## 11. Conclusion

Energy Intelligence demonstrates an end-to-end workflow
from historical energy data to actionable inspection
prioritization.

The prototype supports facility managers in identifying
where engineering investigation should begin.

Future work may include live telemetry, independent
threshold calibration, production security and prospective
evaluation.

No confirmed energy savings, equipment failure prediction
or production readiness is claimed.
