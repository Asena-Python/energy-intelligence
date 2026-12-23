"""Shared Pytest configuration and fixtures."""

pytest_plugins = [
    "tests.fixtures.historical_data",
    "tests.fixtures.forecasting",
    "tests.fixtures.anomalies",
    "tests.fixtures.risk",
    "tests.fixtures.resource_controls",
]
