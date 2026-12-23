"""Request and result contracts for the inference pipeline."""

from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd


@dataclass(frozen=True, slots=True)
class PipelineRequest:
    """Historical inference request for a single building."""

    site_id: str
    building_id: str
    start_date: date
    end_date: date


@dataclass(slots=True)
class PipelineResult:
    """Structured historical inference result."""

    request_metadata: dict[str, Any]

    model_metadata: dict[str, Any]

    data_quality_summary: dict[str, Any]

    forecast_results: pd.DataFrame

    anomaly_results: pd.DataFrame

    anomaly_events: pd.DataFrame

    historical_risk_context: dict[str, Any]

    inspection_recommendations: dict[str, Any]

    execution_summary: dict[str, Any]
