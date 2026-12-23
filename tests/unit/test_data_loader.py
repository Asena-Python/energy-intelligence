"""Unit tests for historical feature data loading."""

from unittest.mock import Mock

import pandas as pd
import pytest

from pipeline import data_loader as loader

from pipeline.config import (
    REQUIRED_METADATA_COLUMNS,
    EXPECTED_FEATURE_COUNT,
)


pytestmark = pytest.mark.unit


@pytest.fixture
def loader_environment(
    valid_request,
    synthetic_feature_data,
    model_feature_schema,
    tmp_path,
    monkeypatch,
):
    """Provide isolated synthetic Parquet resources."""

    data = synthetic_feature_data.copy(deep=True)

    path = tmp_path / f"{valid_request.site_id}.parquet"

    data.to_parquet(
        path,
        engine="pyarrow",
        index=False,
    )

    identity = Mock(return_value={
        "site_id": valid_request.site_id,
        "building_id": valid_request.building_id,
        "feature_path": path,
        "identity_validated": True,
    })

    monkeypatch.setattr(
        loader,
        "validate_building_identity",
        identity,
    )

    return {
        "data": data,
        "path": path,
        "identity": identity,
        "features": list(
            model_feature_schema["feature_order"]
        ),
    }


def load_data(request, environment):

    return loader.load_historical_data(
        request,
        environment["features"],
    )


def write_data(environment, data):

    data.to_parquet(
        environment["path"],
        engine="pyarrow",
        index=False,
    )


def test_valid_historical_data(
    valid_request,
    loader_environment,
):

    result = load_data(
        valid_request,
        loader_environment,
    )

    assert len(result) == 24

    assert result["building_id"].eq(
        valid_request.building_id
    ).all()

    assert result["site_id"].eq(
        valid_request.site_id
    ).all()


def test_identity_validation_called(
    valid_request,
    loader_environment,
):

    load_data(valid_request, loader_environment)

    loader_environment[
        "identity"
    ].assert_called_once_with(valid_request)


def test_required_column_order(
    valid_request,
    loader_environment,
):

    result = load_data(
        valid_request,
        loader_environment,
    )

    expected = list(dict.fromkeys([
        *REQUIRED_METADATA_COLUMNS,
        *loader_environment["features"],
    ]))

    assert result.columns.tolist() == expected

    assert result.columns.is_unique


def test_model_feature_count(
    valid_request,
    loader_environment,
):

    result = load_data(
        valid_request,
        loader_environment,
    )

    features = loader_environment["features"]

    assert len(features) == EXPECTED_FEATURE_COUNT

    assert result[features].shape == (24, 47)


def test_tuple_feature_order(
    valid_request,
    loader_environment,
):

    result = loader.load_historical_data(
        valid_request,
        tuple(loader_environment["features"]),
    )

    assert len(result) == 24


@pytest.mark.parametrize(
    "value",
    [None, "features", 47, {}, set()],
)
def test_invalid_feature_order_type(
    valid_request,
    loader_environment,
    value,
):

    with pytest.raises(
        TypeError,
        match="Feature order must be a list or tuple",
    ):

        loader.load_historical_data(
            valid_request,
            value,
        )


@pytest.mark.parametrize(
    "count",
    [0, 1, 46, 48],
)
def test_invalid_feature_count(
    valid_request,
    loader_environment,
    count,
):

    features = [
        f"feature_{index}"
        for index in range(count)
    ]

    with pytest.raises(
        ValueError,
        match="Expected 47 model features",
    ):

        loader.load_historical_data(
            valid_request,
            features,
        )


@pytest.mark.parametrize(
    "value",
    [None, "", 123, True],
)
def test_invalid_feature_name(
    valid_request,
    loader_environment,
    value,
):

    features = loader_environment["features"].copy()

    features[0] = value

    with pytest.raises(
        ValueError,
        match="Invalid feature names",
    ):

        loader.load_historical_data(
            valid_request,
            features,
        )


def test_duplicate_feature_names(
    valid_request,
    loader_environment,
):

    features = loader_environment["features"].copy()

    features[1] = features[0]

    with pytest.raises(
        ValueError,
        match="Duplicate model features detected",
    ):

        loader.load_historical_data(
            valid_request,
            features,
        )


@pytest.mark.parametrize(
    "column",
    [
        "timestamp",
        "electricity_kwh",
        "electricity_imputed_flag",
        "missing_timestamp_flag",
    ],
)
def test_forbidden_model_features(
    valid_request,
    loader_environment,
    column,
):

    features = loader_environment["features"].copy()

    features[-1] = column

    with pytest.raises(
        ValueError,
        match="Target or metadata leakage detected",
    ):

        loader.load_historical_data(
            valid_request,
            features,
        )


@pytest.mark.parametrize(
    "column",
    [
        "timestamp",
        "electricity_kwh",
        "electricity_imputed_flag",
        "missing_timestamp_flag",
        "building_id",
        "site_id",
        "primaryspaceusage",
        "synthetic_feature_01",
    ],
)
def test_missing_required_columns(
    valid_request,
    loader_environment,
    column,
):

    data = loader_environment["data"].drop(
        columns=[column]
    )

    write_data(loader_environment, data)

    with pytest.raises(
        ValueError,
        match="Missing historical columns",
    ):

        load_data(valid_request, loader_environment)


def test_extra_columns_excluded(
    valid_request,
    loader_environment,
):

    data = loader_environment["data"].copy()

    data["unused_column"] = 999

    write_data(loader_environment, data)

    result = load_data(
        valid_request,
        loader_environment,
    )

    assert "unused_column" not in result.columns


def test_chronological_ordering(
    valid_request,
    loader_environment,
):

    shuffled = loader_environment["data"].sample(
        frac=1,
        random_state=42,
    )

    write_data(loader_environment, shuffled)

    result = load_data(
        valid_request,
        loader_environment,
    )

    assert result["timestamp"].is_monotonic_increasing

    assert result.index.equals(
        pd.RangeIndex(24)
    )


def test_date_range_filtering(
    valid_request,
    loader_environment,
):

    data = loader_environment["data"]

    previous = data.copy()
    previous["timestamp"] -= pd.Timedelta(days=1)

    following = data.copy()
    following["timestamp"] += pd.Timedelta(days=1)

    combined = pd.concat(
        [previous, data, following],
        ignore_index=True,
    )

    write_data(loader_environment, combined)

    result = load_data(
        valid_request,
        loader_environment,
    )

    assert len(result) == 24

    assert result["timestamp"].min() == pd.Timestamp(
        valid_request.start_date
    )

    assert result["timestamp"].max() == (
        pd.Timestamp(valid_request.end_date)
        + pd.Timedelta(hours=23)
    )


def test_building_filtering(
    valid_request,
    loader_environment,
):

    data = loader_environment["data"]

    other = data.copy()

    other["building_id"] = "Synthetic_Other_Building"

    combined = pd.concat(
        [data, other],
        ignore_index=True,
    )

    write_data(loader_environment, combined)

    result = load_data(
        valid_request,
        loader_environment,
    )

    assert len(result) == 24

    assert result["building_id"].eq(
        valid_request.building_id
    ).all()


def test_site_filtering(
    valid_request,
    loader_environment,
):

    data = loader_environment["data"]

    other = data.copy()

    other["site_id"] = "Synthetic_Other_Site"

    combined = pd.concat(
        [data, other],
        ignore_index=True,
    )

    write_data(loader_environment, combined)

    result = load_data(
        valid_request,
        loader_environment,
    )

    assert len(result) == 24

    assert result["site_id"].eq(
        valid_request.site_id
    ).all()


def test_empty_historical_selection(
    valid_request,
    loader_environment,
):

    data = loader_environment["data"].copy()

    data["timestamp"] += pd.Timedelta(days=10)

    write_data(loader_environment, data)

    with pytest.raises(
        ValueError,
        match="No historical records found",
    ):

        load_data(valid_request, loader_environment)


def test_duplicate_hourly_records(
    valid_request,
    loader_environment,
):

    data = loader_environment["data"]

    duplicated = pd.concat(
        [data, data.iloc[[0]]],
        ignore_index=True,
    )

    write_data(loader_environment, duplicated)

    with pytest.raises(
        ValueError,
        match="Duplicate hourly records detected",
    ):

        load_data(valid_request, loader_environment)


def test_non_hourly_timestamp(
    valid_request,
    loader_environment,
):

    data = loader_environment["data"].copy()

    data.loc[0, "timestamp"] += pd.Timedelta(minutes=15)

    write_data(loader_environment, data)

    with pytest.raises(
        ValueError,
        match="Non-hourly timestamps detected",
    ):

        load_data(valid_request, loader_environment)


@pytest.mark.parametrize(
    "failure_type, error_type, message",
    [
        (
            "missing_timestamp",
            ValueError,
            "Missing timestamps detected",
        ),
        (
            "invalid_timestamp_type",
            TypeError,
            "Invalid timestamp data type",
        ),
        (
            "timezone_aware",
            ValueError,
            "Expected local timezone-naive timestamps",
        ),
        (
            "wrong_site",
            ValueError,
            "Unexpected site identifiers detected",
        ),
        (
            "wrong_building",
            ValueError,
            "Unexpected building identifiers detected",
        ),
        (
            "outside_date_range",
            ValueError,
            "Records outside the requested date range",
        ),
    ],
)
def test_invalid_loaded_data(
    valid_request,
    loader_environment,
    monkeypatch,
    failure_type,
    error_type,
    message,
):

    data = loader_environment["data"].copy(deep=True)

    if failure_type == "missing_timestamp":

        data.loc[0, "timestamp"] = pd.NaT

    elif failure_type == "invalid_timestamp_type":

        data["timestamp"] = data["timestamp"].astype(str)

    elif failure_type == "timezone_aware":

        data["timestamp"] = (
            data["timestamp"].dt.tz_localize("UTC")
        )

    elif failure_type == "wrong_site":

        data.loc[0, "site_id"] = "Unknown_Site"

    elif failure_type == "wrong_building":

        data.loc[0, "building_id"] = "Unknown_Building"

    elif failure_type == "outside_date_range":

        data.loc[0, "timestamp"] -= pd.Timedelta(days=1)

    monkeypatch.setattr(
        loader.pd,
        "read_parquet",
        Mock(return_value=data),
    )

    with pytest.raises(
        error_type,
        match=message,
    ):

        load_data(valid_request, loader_environment)


def test_parquet_read_contract(
    valid_request,
    loader_environment,
    monkeypatch,
):

    reader = Mock(
        return_value=loader_environment["data"].copy()
    )

    monkeypatch.setattr(
        loader.pd,
        "read_parquet",
        reader,
    )

    load_data(valid_request, loader_environment)

    expected_columns = list(dict.fromkeys([
        *REQUIRED_METADATA_COLUMNS,
        *loader_environment["features"],
    ]))

    reader.assert_called_once_with(
        loader_environment["path"],
        engine="pyarrow",
        columns=expected_columns,
        filters=[
            ("site_id", "==", valid_request.site_id),
            ("building_id", "==", valid_request.building_id),
            (
                "timestamp",
                ">=",
                pd.Timestamp(valid_request.start_date),
            ),
            (
                "timestamp",
                "<",
                pd.Timestamp(valid_request.end_date)
                + pd.Timedelta(days=1),
            ),
        ],
    )


@pytest.mark.parametrize(
    "error_type",
    [FileNotFoundError, PermissionError, OSError],
)
def test_parquet_read_failure(
    valid_request,
    loader_environment,
    monkeypatch,
    error_type,
):

    monkeypatch.setattr(
        loader.pd,
        "read_parquet",
        Mock(
            side_effect=error_type(
                "Controlled historical read failure"
            )
        ),
    )

    with pytest.raises(
        error_type,
        match="Controlled historical read failure",
    ):

        load_data(valid_request, loader_environment)


def test_schema_read_failure(
    valid_request,
    loader_environment,
    monkeypatch,
):

    monkeypatch.setattr(
        loader.pq,
        "ParquetFile",
        Mock(
            side_effect=OSError(
                "Controlled schema read failure"
            )
        ),
    )

    with pytest.raises(
        OSError,
        match="Controlled schema read failure",
    ):

        load_data(valid_request, loader_environment)


def test_identity_failure_propagates(
    valid_request,
    loader_environment,
    monkeypatch,
):

    loader_environment["identity"].side_effect = (
        ValueError("Controlled identity failure")
    )

    reader = Mock()

    monkeypatch.setattr(
        loader.pq,
        "ParquetFile",
        reader,
    )

    with pytest.raises(
        ValueError,
        match="Controlled identity failure",
    ):

        load_data(valid_request, loader_environment)

    reader.assert_not_called()


def test_incomplete_hourly_records_preserved(
    valid_request,
    loader_environment,
):

    data = loader_environment["data"].drop(
        index=[5, 12]
    )

    write_data(loader_environment, data)

    result = load_data(
        valid_request,
        loader_environment,
    )

    assert len(result) == 22

    assert result["timestamp"].is_unique


def test_missing_consumption_preserved(
    valid_request,
    loader_environment,
):

    data = loader_environment["data"].copy()

    data.loc[0, "electricity_kwh"] = float("nan")

    write_data(loader_environment, data)

    result = load_data(
        valid_request,
        loader_environment,
    )

    assert len(result) == 24

    assert result["electricity_kwh"].isna().sum() == 1


def test_loader_deterministic(
    valid_request,
    loader_environment,
):

    first = load_data(
        valid_request,
        loader_environment,
    )

    second = load_data(
        valid_request,
        loader_environment,
    )

    pd.testing.assert_frame_equal(first, second)


def test_loader_does_not_modify_source_file(
    valid_request,
    loader_environment,
):

    path = loader_environment["path"]

    original = path.read_bytes()

    load_data(valid_request, loader_environment)

    assert path.read_bytes() == original
