# Energy Intelligence
# Model Portability and Registry Migration Report

## 1. Executive Summary

The existing LightGBM forecasting model was successfully
repackaged to resolve Python module portability issues
identified during isolated inference validation.

Packaging revision 2 was registered as Registry Version 2
and promoted to the champion alias after successful
portability and prediction consistency validation.

The original trained model, model weights, application
version and historical evaluation results were preserved.

No model retraining was performed.

## 2. Model Identity

| Attribute | Value |
|---|---|
| Project | Energy Intelligence |
| Dataset | Building Data Genome Project 2 |
| Model | LightGBM_Optimized |
| Framework | LightGBM |
| Model Flavor | MLflow PyFunc |
| Application Version | 1.0.0 |
| Packaging Revision | 2 |
| Source Registry Version | 1 |
| Current Registry Version | 2 |
| Active Alias | champion |
| Forecast Horizon | 1 hour |
| Target | electricity_kwh |
| Input Features | 47 |
| Numerical Features | 43 |
| Categorical Features | 4 |
| Deployment Scope | Local Historical Demo |

## 3. Original Packaging Issue

The original MLflow package could be loaded from the
project environment but failed when loaded from an
isolated Python process outside the project directory.

The observed exception was:

    ModuleNotFoundError: No module named 'mlops'

The serialized Python model referenced the module:

    mlops.forecasting_pyfunc

However, the original packaging configuration flattened
the wrapper file into the package code directory instead
of preserving its Python package hierarchy.

This created an implicit dependency on the original
project source directory.

## 4. Packaging Correction

Packaging revision 2 preserves the required Python
package structure:

    code/
        mlops/
            __init__.py
            forecasting_pyfunc.py
        src/
            __init__.py
            forecasting.py

Only the packaging structure was corrected.

The original forecasting artifacts and preprocessing
configuration were preserved.

The application model version remains 1.0.0.

The uploaded portable package contains 21 files with
a total size of 35,326,045 bytes.

Artifact integrity was verified using SHA-256 checksums.

## 5. Local Package Validation

| Validation | Result |
|---|---|
| Package Structure Validation | 5/5 PASSED |
| Package Validation | 21/21 PASSED |
| Isolated Local Portability | 14/14 PASSED |
| Maximum Prediction Difference | 0.0 kWh |

The isolated process was executed outside the project
directory using Python isolated mode and without the
project PYTHONPATH.

The required Python modules were loaded from the
packaged code directory.

This confirms independence from the original project
source directory under the tested environment.

## 6. MLflow Run Traceability

### Original Model Import Run

- Run ID: 2ea0672649e84e7ba3eb79481bf391f3
- Status: FINISHED
- Parameters: 42
- Metrics: 25
- Registry Version: 1
- Run Type: Retrospective Model Import

### Packaging Correction Run

- Run ID: b5f47cd05ff743a78d7daee132129f3c
- Registry Version: 2
- Packaging Revision: 2
- Parameters: 0
- Metrics: 0
- Run Type: Model Packaging Correction

The packaging correction run is separate from the
original model import run.

Historical training and evaluation metrics remain
associated with the original run.

At the evidence audit, the packaging run was RUNNING
and awaiting documentation upload and finalization.

## 7. Registry Versioning and Champion Migration

| Attribute | Version 1 | Version 2 |
|---|---|---|
| Registry Status | READY | READY |
| Application Version | 1.0.0 | 1.0.0 |
| Lifecycle Status | Superseded | Champion |
| Active Champion | No | Yes |
| Model Weights Changed | No | No |
| Retraining Performed | No | No |

Registry Version 1 was retained for traceability.

Registry Version 2 was validated before the champion
alias was migrated.

The champion alias now resolves to Registry Version 2.

Registry version numbers represent registered model
packages and do not necessarily represent retraining
or changes to the application model version.

## 8. Isolated Registry Portability

| Validation | Result |
|---|---|
| Isolated Registry Checks | 18/18 PASSED |
| Historical Validation Records | 2,208 |
| Required Features | 47 |
| Original MAE | 0.684176 kWh |
| Registry MAE | 0.684176 kWh |
| Original RMSE | 1.457232 kWh |
| Registry RMSE | 1.457232 kWh |
| Maximum Prediction Difference | 0.0 kWh |

The registry model was loaded in an isolated Python
process using its explicit registry version URI.

The packaged Python modules were resolved without
accessing the original project source directory.

Batch, single-record and reordered-feature predictions
were consistent with the original forecasting model.

## 9. Inference Input Compatibility

| Validation | Result |
|---|---|
| Input Schema Checks | 26/26 PASSED |
| Sample Records | 48 |
| Required Features | 47 |
| Numerical Features | 43 |
| Categorical Features | 4 |
| Maximum Prediction Difference | 0.0 kWh |

Validation covered supported input variations,
missing values, feature ordering and invalid input
rejection.

The registry inference service pins the resolved
registry version when the model is loaded.

## 10. Multi-Building Regression

| Attribute | Result |
|---|---|
| Validation Checks | 24/24 PASSED |
| Sites | 19 |
| Buildings | 95 |
| Building Types | 14 |
| Historical Records | 15,960 |
| Original MAE | 8.079984 kWh |
| Registry MAE | 8.079984 kWh |
| Original RMSE | 26.321588 kWh |
| Registry RMSE | 26.321588 kWh |
| Maximum Prediction Difference | 0.0 kWh |

Prediction consistency was verified across a sampled
portfolio covering all 19 sites.

This validation does not represent a complete
portfolio-wide regression test.

## 11. Inference Performance

| Batch Size | Mean Latency (ms) | Records per Second |
|---:|---:|---:|
| 1 | 50.562 | 19.78 |
| 24 | 47.621 | 503.98 |
| 168 | 53.857 | 3119.38 |
| 1000 | 85.507 | 11695.00 |
| 2208 | 127.628 | 17300.32 |
| 10000 | 403.825 | 24763.18 |

Performance validation: 24/24 PASSED.

Benchmark scenarios: 12.

Timed inference operations: 60.

Registry model loading time: 0.7183 seconds.

Original model loading time: 0.4529 seconds.

Sampled peak process memory: 983.59 MiB.

Final process memory: 983.65 MiB.

Memory measurements represent the Python process
with both forecasting models loaded.

The benchmark was performed locally using sequential
inference operations and five timed repetitions per
model and batch-size combination.

## 12. Performance Comparison

| Metric | Registry V1 | Registry V2 |
|---|---:|---:|
| Loading Time (seconds) | 1.1233 | 0.7183 |
| Batch 10000 Latency (ms) | 420.354 | 403.825 |
| Maximum Measured Throughput | 23789.45 | 24763.18 |
| Sampled Peak Process Memory (MiB) | 978.84 | 983.59 |

Version 2 preserved prediction consistency.

Lower loading time and improved large-batch throughput
were observed in the Version 2 benchmark.

Small-batch latency increased.

These differences cannot be attributed exclusively
to the packaging correction because system load and
runtime conditions may vary between benchmark runs.

## 13. Versioning Compatibility

The following active validation modules were updated
to resolve the current champion registry version:

- mlops/validate_inference_inputs.py
- mlops/validate_multi_building_inference.py
- mlops/validate_inference_performance.py

Version-specific report filenames prevent overwriting
the original Version 1 validation reports.

Application model version checks remain in place.

## 14. Legacy Module Protection

The following historical Version 1 operations were
protected against accidental execution after migration:

- register_model_version
- configure_model_alias
- validate_model_registry
- validate_registry_integration
- finalize_mlflow_run

The shared protection mechanism is implemented in:

    mlops/legacy_guard.py

| Validation | Result |
|---|---|
| Legacy Protection Update | 24/24 PASSED |
| Legacy Protection Runtime Test | 20/20 PASSED |
| Legacy Operations Blocked | 5/5 |
| Shared Helper Functions Preserved | 2/2 |
| Historical Reports Preserved | 6/6 |
| Registry Metadata Unchanged | True |

This mechanism provides application-level protection.

It does not replace MLflow authentication,
authorization or access-control policies.

## 15. Validation Evidence Summary

| Validation Stage | Passed | Total |
|---|---:|---:|
| Package Structure | 5 | 5 |
| Portable Package | 21 | 21 |
| Isolated Local Portability | 14 | 14 |
| Packaging Run Initialization | 17 | 17 |
| Artifact Upload and Integrity | 18 | 18 |
| Portable Model Registration | 27 | 27 |
| Isolated Registry Portability | 18 | 18 |
| Portability Metadata | 17 | 17 |
| Champion Migration | 25 | 25 |
| Input Compatibility Update | 12 | 12 |
| Input Regression | 26 | 26 |
| Multi-Building Regression | 24 | 24 |
| Performance Compatibility Update | 13 | 13 |
| Performance Regression | 24 | 24 |
| Legacy Protection Update | 24 | 24 |
| Legacy Protection Runtime | 20 | 20 |

These are stage-level validation results.

Some checks overlap across stages and must not be
interpreted as independent statistical tests.

## 16. Validation Report Inventory

New Version 2 reports:

- multi_building_inference_validation_v2.csv
- inference_performance_validation_v2.csv
- model_loading_performance_v2.csv
- model_portability_report.md

Original Version 1 reports remain unchanged.

### SHA-256 Evidence

multi_building_inference_validation_v2.csv:

    b9305df95785b41affc792a6ade76b8d2f4271a9e7a3afdadb44c1fa07a977ad

inference_performance_validation_v2.csv:

    9b367d4623224481e360c455b39bd3100de47c3ab95badd1f31e1636d1d8b41d

model_loading_performance_v2.csv:

    815a73e3912cc860e45deeaaf28d5ea9a57860b37ac0369773b86b835df239c0

## 17. Reproducibility

The validation environment uses Python 3.12.9
and MLflow 3.19.0.

The local MLflow server and populated registry
must be available.

Required historical datasets and forecasting
artifacts must also be available.

Current champion regression commands:

    python -m mlops.validate_inference_inputs
    python -m mlops.validate_multi_building_inference
    python -m mlops.validate_inference_performance

Packaging migration scripts are phase-specific.

They reference the original run, packaging run and
registry migration state and must not be executed
indiscriminately against an already migrated registry.

Repeated benchmark execution may change timing results
and overwrite reports for the same registry version.

## 18. Known Limitations

- Independent dependency environment recreation
  has not yet been validated.
- Docker container execution has not yet been validated.
- Production deployment has not been performed.
- Live electricity meter integration is not available.
- Validation uses historical pre-engineered features.
- Full portfolio inference regression is not established.
- Concurrent inference and HTTP load testing are pending.
- Benchmark measurements are environment-dependent.
- Forecast deviations do not establish equipment faults.
- Prediction accuracy does not represent energy savings.

The MLflow type-hint recommendation was observed during
model loading. It did not prevent successful inference
or validation.

## 19. Conclusion and Next Steps

Packaging revision 2 resolves the observed Python
module portability issue under the tested environment.

The original trained model and historical evaluation
results remain preserved.

Registry Version 2 is the current champion and
successfully passed the documented regression tests.

The remaining administrative tasks at report creation
are report upload, registry metadata finalization,
packaging run finalization and Git version control.

The next engineering objective is the automated
inference pipeline integrating forecasting,
anomaly detection and inspection prioritization.

