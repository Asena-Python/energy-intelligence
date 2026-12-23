"""Validate external resource availability and test selection."""

from unittest.mock import Mock

import pytest

from tests.fixtures import resource_controls as controls


pytestmark = pytest.mark.unit


def test_historical_artifacts_available(
    tmp_path,
    monkeypatch,
):

    features = tmp_path / "features"
    features.mkdir()

    (features / "synthetic.parquet").touch()

    monkeypatch.setattr(
        controls,
        "FEATURE_DATA_DIR",
        features,
    )

    for name in [
        "THRESHOLD_REGISTRY_PATH",
        "RISK_INVENTORY_PATH",
        "INSPECTION_ACTION_PLAN_PATH",
        "DATA_QUALITY_ACTION_PLAN_PATH",
    ]:

        path = tmp_path / f"{name}.parquet"
        path.touch()

        monkeypatch.setattr(
            controls,
            name,
            path,
        )

    assert controls.historical_data_available() is True


def test_missing_feature_directory(
    tmp_path,
    monkeypatch,
):

    monkeypatch.setattr(
        controls,
        "FEATURE_DATA_DIR",
        tmp_path / "missing",
    )

    assert controls.historical_data_available() is False


def test_empty_feature_directory(
    tmp_path,
    monkeypatch,
):

    monkeypatch.setattr(
        controls,
        "FEATURE_DATA_DIR",
        tmp_path,
    )

    assert controls.historical_data_available() is False


def test_missing_required_artifact(
    tmp_path,
    monkeypatch,
):

    (tmp_path / "synthetic.parquet").touch()

    monkeypatch.setattr(
        controls,
        "FEATURE_DATA_DIR",
        tmp_path,
    )

    monkeypatch.setattr(
        controls,
        "THRESHOLD_REGISTRY_PATH",
        tmp_path / "missing.parquet",
    )

    assert controls.historical_data_available() is False


def test_mlflow_health_success(monkeypatch):

    response = Mock()
    response.status = 200

    connection = Mock()
    connection.__enter__ = Mock(
        return_value=response
    )
    connection.__exit__ = Mock(
        return_value=False
    )

    opener = Mock(return_value=connection)

    monkeypatch.setattr(
        controls,
        "urlopen",
        opener,
    )

    assert controls.mlflow_server_available(
        "http://127.0.0.1:5000"
    ) is True

    opener.assert_called_once_with(
        "http://127.0.0.1:5000/health",
        timeout=2,
    )


def test_mlflow_health_failure(monkeypatch):

    opener = Mock(
        side_effect=ConnectionRefusedError(
            "Controlled connection failure"
        )
    )

    monkeypatch.setattr(
        controls,
        "urlopen",
        opener,
    )

    assert controls.mlflow_server_available(
        "http://127.0.0.1:5000"
    ) is False


def test_mlflow_timeout(monkeypatch):

    monkeypatch.setattr(
        controls,
        "urlopen",
        Mock(side_effect=TimeoutError),
    )

    assert controls.mlflow_server_available(
        "http://127.0.0.1:5000"
    ) is False


@pytest.mark.parametrize(
    "uri",
    [
        "file:///tmp/mlruns",
        "sqlite:///mlflow.db",
        "",
    ],
)
def test_unsupported_mlflow_uri(uri, monkeypatch):

    opener = Mock()

    monkeypatch.setattr(
        controls,
        "urlopen",
        opener,
    )

    assert controls.mlflow_server_available(uri) is False

    opener.assert_not_called()


@pytest.mark.parametrize(
    "markers, external, slow, expected_skips",
    [
        ([], False, False, 0),
        (["requires_data"], False, False, 1),
        (["requires_mlflow"], False, False, 1),
        (["slow"], False, False, 1),
        (["requires_data"], True, False, 0),
        (["requires_mlflow"], True, False, 0),
        (["slow"], False, True, 0),
        (["requires_data", "slow"], False, False, 2),
        (["requires_data", "slow"], True, False, 1),
        (["requires_data", "slow"], True, True, 0),
    ],
)
def test_resource_marker_selection(
    markers,
    external,
    slow,
    expected_skips,
):

    config = Mock()

    options = {
        "--run-external": external,
        "--run-slow": slow,
    }

    config.getoption.side_effect = options.__getitem__

    item = Mock()

    item.get_closest_marker.side_effect = (
        lambda name: object()
        if name in markers
        else None
    )

    controls.pytest_collection_modifyitems(
        config,
        [item],
    )

    assert item.add_marker.call_count == expected_skips
