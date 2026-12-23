"""External resource availability controls for automated tests."""

from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

import pytest

from pipeline.config import (
    FEATURE_DATA_DIR,
    THRESHOLD_REGISTRY_PATH,
    RISK_INVENTORY_PATH,
    INSPECTION_ACTION_PLAN_PATH,
    DATA_QUALITY_ACTION_PLAN_PATH,
)


def historical_data_available():
    """Check whether required historical artifacts exist."""

    required_files = [
        THRESHOLD_REGISTRY_PATH,
        RISK_INVENTORY_PATH,
        INSPECTION_ACTION_PLAN_PATH,
        DATA_QUALITY_ACTION_PLAN_PATH,
    ]

    feature_directory = Path(FEATURE_DATA_DIR)

    return (
        feature_directory.is_dir()
        and any(feature_directory.glob("*.parquet"))
        and all(
            Path(path).is_file()
            for path in required_files
        )
    )


def mlflow_server_available(tracking_uri):
    """Check HTTP connectivity to the MLflow server."""

    parsed = urlparse(tracking_uri)

    if parsed.scheme not in ("http", "https"):
        return False

    health_url = tracking_uri.rstrip("/") + "/health"

    try:

        with urlopen(
            health_url,
            timeout=2,
        ) as response:

            return response.status == 200

    except (OSError, ValueError):

        return False


def pytest_addoption(parser):

    group = parser.getgroup("energy-intelligence")

    group.addoption(
        "--run-external",
        action="store_true",
        default=False,
        help="Enable tests requiring historical data or MLflow.",
    )

    group.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="Enable computationally expensive tests.",
    )


def pytest_collection_modifyitems(config, items):

    run_external = config.getoption("--run-external")
    run_slow = config.getoption("--run-slow")

    for item in items:

        requires_external = (
            item.get_closest_marker("requires_data")
            is not None
            or item.get_closest_marker("requires_mlflow")
            is not None
        )

        if requires_external and not run_external:

            item.add_marker(
                pytest.mark.skip(
                    reason="External tests require --run-external."
                )
            )

        if (
            item.get_closest_marker("slow") is not None
            and not run_slow
        ):

            item.add_marker(
                pytest.mark.skip(
                    reason="Slow tests require --run-slow."
                )
            )


@pytest.fixture(scope="session")
def require_historical_data():
    """Skip when required historical artifacts are unavailable."""

    if not historical_data_available():

        pytest.skip(
            "Required historical data artifacts are unavailable."
        )

    return True


@pytest.fixture(scope="session")
def require_mlflow_server():
    """Skip when the configured MLflow server is unavailable."""

    from mlops.mlflow_config import TRACKING_URI

    if not mlflow_server_available(TRACKING_URI):

        pytest.skip(
            "Configured MLflow server is unavailable."
        )

    return TRACKING_URI


@pytest.fixture(autouse=True)
def enforce_external_requirements(request):
    """Apply resource checks automatically to marked tests."""

    if request.node.get_closest_marker("requires_data"):

        request.getfixturevalue(
            "require_historical_data"
        )

    if request.node.get_closest_marker("requires_mlflow"):

        request.getfixturevalue(
            "require_mlflow_server"
        )
