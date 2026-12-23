"""Central orchestration for historical energy inference."""

from time import perf_counter

from pipeline.config import (
    PIPELINE_NAME,
    PIPELINE_VERSION,
    EXECUTION_MODE,
    MODEL_ALIAS,
    FORECAST_HORIZON_HOURS,
    LIVE_DATA_ENABLED,
    RETRAINING_ENABLED,
    PRODUCTION_DEPLOYED,
)

from pipeline.contracts import PipelineResult

from pipeline.result_validation import (
    validate_pipeline_result,
)

from pipeline.input_validation import validate_request

from pipeline.data_loader import load_historical_data

from pipeline.data_quality import assess_data_quality

from pipeline.forecasting import (
    initialize_forecaster,
    generate_forecasts,
)

from pipeline.forecast_output import (
    build_forecast_output,
    calculate_forecast_metrics,
)

from pipeline.anomaly_detection import (
    initialize_threshold_registry,
)

from pipeline.anomaly_output import (
    generate_anomaly_output,
)

from pipeline.risk_output import (
    initialize_risk_resources,
    generate_risk_output,
)


class EnergyInferencePipeline:
    """Reusable historical inference pipeline."""

    def __init__(self):

        started = perf_counter()

        self.model = initialize_forecaster()

        self.thresholds = (
            initialize_threshold_registry()
        )

        (
            self.risk_inventory,
            self.inspection_plan,
            self.data_quality_plan,
        ) = initialize_risk_resources()

        self.initialization_seconds = (
            perf_counter() - started
        )

    def get_pipeline_info(self):
        """Return pipeline configuration and resource metadata."""

        return {
            "pipeline_name": PIPELINE_NAME,

            "pipeline_version": PIPELINE_VERSION,

            "execution_mode": EXECUTION_MODE,

            "model_alias": MODEL_ALIAS,

            "forecast_horizon_hours":
                FORECAST_HORIZON_HOURS,

            "model_metadata":
                self.model.get_model_info(),

            "threshold_registry_buildings":
                len(self.thresholds),

            "risk_inventory_buildings":
                len(self.risk_inventory),

            "inspection_plan_buildings":
                len(self.inspection_plan),

            "data_quality_plan_buildings":
                len(self.data_quality_plan),

            "initialization_seconds":
                self.initialization_seconds,

            "live_data_enabled":
                LIVE_DATA_ENABLED,

            "retraining_enabled":
                RETRAINING_ENABLED,

            "production_deployed":
                PRODUCTION_DEPLOYED,
        }

    def run(self, request):
        """Execute historical inference for one building."""

        started = perf_counter()

        stage_timings = {}

        # Stage 1: Request validation

        stage_started = perf_counter()

        validate_request(request)

        stage_timings["request_validation"] = (
            perf_counter() - stage_started
        )

        # Stage 2: Historical data loading

        stage_started = perf_counter()

        data = load_historical_data(
            request,
            self.model.feature_order,
        )

        stage_timings["historical_data_loading"] = (
            perf_counter() - stage_started
        )

        # Stage 3: Data quality assessment

        stage_started = perf_counter()

        quality_data, quality_summary = (
            assess_data_quality(
                data,
                request,
            )
        )

        stage_timings["data_quality_assessment"] = (
            perf_counter() - stage_started
        )

        # Stage 4: Feature preparation and forecasting

        stage_started = perf_counter()

        (
            predictions,
            model_metadata,
            feature_summary,
            forecast_summary,
        ) = generate_forecasts(
            quality_data,
            self.model,
        )

        stage_timings["feature_preparation_forecasting"] = (
            perf_counter() - stage_started
        )

        # Stage 5: Forecast output and evaluation

        stage_started = perf_counter()

        forecasts = build_forecast_output(
            quality_data,
            predictions,
        )

        forecast_metrics = (
            calculate_forecast_metrics(
                forecasts
            )
        )

        stage_timings["forecast_output_evaluation"] = (
            perf_counter() - stage_started
        )

        # Stage 6: Anomaly detection and event aggregation

        stage_started = perf_counter()

        (
            anomalies,
            events,
            anomaly_summary,
        ) = generate_anomaly_output(
            forecasts,
            self.thresholds,
            request,
        )

        stage_timings["anomaly_detection"] = (
            perf_counter() - stage_started
        )

        # Stage 7: Historical risk and recommendations

        stage_started = perf_counter()

        (
            risk_context,
            recommendations,
            risk_summary,
        ) = generate_risk_output(
            request,
            self.risk_inventory,
            self.inspection_plan,
            self.data_quality_plan,
        )

        stage_timings["historical_risk_recommendations"] = (
            perf_counter() - stage_started
        )

        # Stage 8: Structured result assembly

        stage_started = perf_counter()

        if not (
            len(data)
            == len(quality_data)
            == len(predictions)
            == len(forecasts)
            == len(anomalies)
        ):

            raise RuntimeError(
                "Pipeline hourly record accounting failed."
            )

        if not forecasts.index.equals(anomalies.index):

            raise RuntimeError(
                "Forecast and anomaly index mismatch."
            )

        identity_columns = [
            "timestamp",
            "building_id",
            "site_id",
        ]

        for column in identity_columns:

            if not forecasts[column].reset_index(
                drop=True
            ).astype(str).equals(
                anomalies[column].reset_index(
                    drop=True
                ).astype(str)
            ):

                raise RuntimeError(
                    f"Pipeline identity mismatch: {column}"
                )

        request_metadata = {
            "site_id": request.site_id,

            "building_id": request.building_id,

            "start_date":
                request.start_date.isoformat(),

            "end_date":
                request.end_date.isoformat(),

            "timestamp_convention": "local",

            "date_range_inclusive": True,

            "execution_mode": EXECUTION_MODE,
        }

        execution_summary = {
            "pipeline_name": PIPELINE_NAME,

            "pipeline_version": PIPELINE_VERSION,

            "execution_mode": EXECUTION_MODE,

            "execution_status": "Completed",

            "loaded_records": len(data),

            "forecast_records": len(forecasts),

            "anomaly_records": len(anomalies),

            "anomaly_events": len(events),

            "records_dropped": 0,

            "feature_summary": feature_summary,

            "forecast_summary": forecast_summary,

            "forecast_metrics": forecast_metrics,

            "anomaly_summary": anomaly_summary,

            "risk_summary": risk_summary,

            "integrity": {
                "hourly_records_preserved": True,

                "forecast_anomaly_alignment_validated":
                    True,

                "historical_risk_context_validated":
                    True,
            },

            "methodology": {
                "live_data_enabled":
                    LIVE_DATA_ENABLED,

                "retraining_performed": False,

                "risk_score_recalculated": False,

                "confirmed_fault_detection": False,

                "energy_savings_estimated": False,

                "production_deployed":
                    PRODUCTION_DEPLOYED,
            },
        }

        result = PipelineResult(
            request_metadata=request_metadata,

            model_metadata=model_metadata,

            data_quality_summary=quality_summary,

            forecast_results=forecasts,

            anomaly_results=anomalies,

            anomaly_events=events,

            historical_risk_context=risk_context,

            inspection_recommendations=recommendations,

            execution_summary=execution_summary,
        )

        stage_timings["structured_result_assembly"] = (
            perf_counter() - stage_started
        )

        execution_summary["stage_timings_seconds"] = (
            stage_timings
        )

        execution_summary["total_execution_seconds"] = (
            perf_counter() - started
        )

        execution_summary["initialization_seconds"] = (
            self.initialization_seconds
        )

        execution_summary["completed_stages"] = (
            len(stage_timings)
        )

        validation_started = perf_counter()

        validation = validate_pipeline_result(
            result,
            request,
        )

        execution_summary["result_validation"] = (
            validation
        )

        execution_summary["result_validation_seconds"] = (
            perf_counter() - validation_started
        )

        execution_summary["total_execution_seconds"] = (
            perf_counter() - started
        )

        return result
