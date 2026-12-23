"""API configuration."""

API_TITLE = "Energy Intelligence API"
API_VERSION = "1.0.0"
API_PREFIX = "/api/v1"
API_HOST = "127.0.0.1"
API_PORT = 8000

API_DESCRIPTION = """
Historical building-level energy intelligence service.

Provides:

- Hourly electricity consumption forecasting.
- Anomaly detection and event aggregation.
- Historical risk assessment.
- Engineering inspection recommendations.
- Data quality and execution metadata.

The service uses a registered LightGBM forecasting model
and prepared historical BDG2 artifacts.

Anomaly candidates are not confirmed equipment faults.
Historical risk scores are not recalculated for the
requested inference window.

Live data, automatic retraining and verified energy
savings are outside the current service scope.
"""

OPENAPI_TAGS = [
    {
        "name": "System",
        "description": "Service information and health checks.",
    },
    {
        "name": "Model",
        "description": "Registered forecasting model metadata.",
    },
    {
        "name": "Pipeline",
        "description": "Historical inference pipeline metadata.",
    },
    {
        "name": "Inference",
        "description": "Building-level historical energy analysis.",
    },
]
