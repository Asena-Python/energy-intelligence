# Historical Model Monitoring Report

## Scope

Reference: July–September 2017.
Monitoring: October–December 2017.
Coverage: 19 sites and 47 model features.

## Methodology

Numerical drift is measured using PSI and the KS
statistic. Categorical drift uses Jensen-Shannon
divergence. Drift samples are capped at 50,000
records per site and period.

Performance metrics use available valid historical
predictions. Bias is defined as actual minus predicted.

## Results

- Feature drift evaluations: 2,679
- Evaluated predictions: 3,345,262
- Overall MAE: 6.2339 kWh
- Overall RMSE: 61.5343 kWh
- Total alerts: 712
- Critical alerts: 501
- Warning alerts: 211
- Calendar-related alerts: 285
- Critical performance windows: 4

## Key Findings

Bull exhibited substantial performance deterioration
in November relative to its validation reference.

Lamb exhibited persistent relative MAE increases
across all three monitoring months.

Crow exhibited complete target exclusion in December.
Moose and Cockatoo also require data-quality review.

Calendar drift must be distinguished from unexpected
changes in consumption behavior.

## Limitations

This is a retrospective monitoring simulation.

The reference period was previously used for model
selection and is not an independent production baseline.

Monitoring thresholds are initial engineering
heuristics, not validated production alarm limits.

Prediction availability varies across sites and months.
Performance metrics describe available observations
and do not necessarily match the original common
evaluation subset used for baseline comparisons.

Sampled feature distributions are not full-population
drift measurements. Seasonal changes, sample composition
and missingness can affect drift statistics.

No confirmed equipment faults, energy savings,
live monitoring or automatic retraining are claimed.

## Recommended Actions

- Investigate extreme November errors at Bull.
- Review persistent relative error increases at Lamb.
- Investigate missing and excluded data at Crow.
- Review data quality at Moose and Cockatoo.
- Calibrate thresholds with future operational data.
