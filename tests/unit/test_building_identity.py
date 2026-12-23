"""Unit tests for historical building identity validation."""

from dataclasses import replace
from unittest.mock import Mock

import pandas as pd
import pytest

from pipeline import input_validation as validation


pytestmark = pytest.mark.unit


@pytest.fixture
def identity_environment(
    valid_request,
    tmp_path,
    monkeypatch,
):
    """Provide isolated inventory and feature file resources."""

    inventory = pd.DataFrame({
        "site_id": [
            valid_request.site_id,
            valid_request.site_id,
            "Synthetic_Other_Site",
        ],
        "building_id": [
            valid_request.building_id,
            "Lamb_Synthetic_Second",
            "Synthetic_Other_Building",
        ],
    })

    inventory_path = tmp_path / "risk_inventory.parquet"

    feature_path = (
        tmp_path / f"{valid_request.site_id}.parquet"
    )

    feature_path.touch()

    reader = Mock(
        side_effect=lambda *args, **kwargs:
            inventory.copy(deep=True)
    )

    monkeypatch.setattr(
        validation,
        "RISK_INVENTORY_PATH",
        inventory_path,
    )

    monkeypatch.setattr(
        validation,
        "FEATURE_DATA_DIR",
        tmp_path,
    )

    monkeypatch.setattr(
        validation.pd,
        "read_parquet",
        reader,
    )

    return {
        "inventory": inventory,
        "inventory_path": inventory_path,
        "feature_path": feature_path,
        "reader": reader,
    }


def test_valid_building_identity(
    valid_request,
    identity_environment,
):

    result = validation.validate_building_identity(
        valid_request
    )

    assert result == {
        "site_id": valid_request.site_id,
        "building_id": valid_request.building_id,
        "feature_path": identity_environment["feature_path"],
        "identity_validated": True,
    }


def test_inventory_read_contract(
    valid_request,
    identity_environment,
):

    validation.validate_building_identity(valid_request)

    identity_environment["reader"].assert_called_once_with(
        identity_environment["inventory_path"],
        columns=["site_id", "building_id"],
    )


def test_second_building_same_site(
    valid_request,
    identity_environment,
):

    request = replace(
        valid_request,
        building_id="Lamb_Synthetic_Second",
    )

    result = validation.validate_building_identity(request)

    assert result["building_id"] == request.building_id
    assert result["identity_validated"] is True


def test_unknown_site(
    valid_request,
    identity_environment,
):

    request = replace(
        valid_request,
        site_id="Unknown_Site",
    )

    with pytest.raises(
        ValueError,
        match="Unknown site",
    ):
        validation.validate_building_identity(request)


def test_unknown_building(
    valid_request,
    identity_environment,
):

    request = replace(
        valid_request,
        building_id="Unknown_Building",
    )

    with pytest.raises(
        ValueError,
        match="Unknown building",
    ):
        validation.validate_building_identity(request)


def test_building_site_mismatch(
    valid_request,
    identity_environment,
):

    request = replace(
        valid_request,
        building_id="Synthetic_Other_Building",
    )

    with pytest.raises(
        ValueError,
        match="Building does not belong to the requested site",
    ):
        validation.validate_building_identity(request)


@pytest.mark.parametrize(
    "column",
    ["site_id", "building_id"],
)
@pytest.mark.parametrize(
    "value",
    [None, pd.NA],
)
def test_missing_inventory_identity(
    valid_request,
    identity_environment,
    column,
    value,
):

    identity_environment["inventory"].loc[0, column] = value

    with pytest.raises(
        RuntimeError,
        match="Missing identifiers in building inventory",
    ):
        validation.validate_building_identity(valid_request)


@pytest.mark.parametrize(
    "same_site",
    [True, False],
)
def test_duplicate_building_identity(
    valid_request,
    identity_environment,
    same_site,
):

    inventory = identity_environment["inventory"]

    inventory.loc[2, "building_id"] = (
        valid_request.building_id
    )

    if same_site:

        inventory.loc[2, "site_id"] = valid_request.site_id

    with pytest.raises(
        RuntimeError,
        match="Duplicate building identifiers in inventory",
    ):
        validation.validate_building_identity(valid_request)


def test_empty_inventory(
    valid_request,
    identity_environment,
):

    identity_environment["reader"].side_effect = None

    identity_environment["reader"].return_value = (
        pd.DataFrame(
            columns=["site_id", "building_id"]
        )
    )

    with pytest.raises(
        ValueError,
        match="Unknown site",
    ):
        validation.validate_building_identity(valid_request)


def test_missing_feature_file(
    valid_request,
    identity_environment,
):

    identity_environment["feature_path"].unlink()

    with pytest.raises(
        FileNotFoundError,
        match="Historical feature data unavailable",
    ):
        validation.validate_building_identity(valid_request)


def test_feature_path_is_directory(
    valid_request,
    identity_environment,
):

    path = identity_environment["feature_path"]

    path.unlink()
    path.mkdir()

    with pytest.raises(
        FileNotFoundError,
        match="Historical feature data unavailable",
    ):
        validation.validate_building_identity(valid_request)


@pytest.mark.parametrize(
    "error_type",
    [
        FileNotFoundError,
        PermissionError,
        OSError,
    ],
)
def test_inventory_read_failure(
    valid_request,
    identity_environment,
    error_type,
):

    identity_environment["reader"].side_effect = (
        error_type("Controlled inventory read failure")
    )

    with pytest.raises(
        error_type,
        match="Controlled inventory read failure",
    ):
        validation.validate_building_identity(valid_request)


@pytest.mark.parametrize(
    "field, value, error_type",
    [
        ("site_id", "../Lamb", ValueError),
        ("building_id", "", ValueError),
        ("site_id", None, TypeError),
        ("start_date", "2017-10-01", TypeError),
    ],
)
def test_invalid_request_rejected_before_io(
    valid_request,
    identity_environment,
    field,
    value,
    error_type,
):

    request = replace(
        valid_request,
        **{field: value},
    )

    with pytest.raises(error_type):

        validation.validate_building_identity(request)

    identity_environment["reader"].assert_not_called()


def test_inventory_not_mutated(
    valid_request,
    identity_environment,
):

    inventory = identity_environment["inventory"]

    original = inventory.copy(deep=True)

    identity_environment["reader"].side_effect = None
    identity_environment["reader"].return_value = inventory

    validation.validate_building_identity(valid_request)

    pd.testing.assert_frame_equal(
        inventory,
        original,
    )


def test_identity_validation_deterministic(
    valid_request,
    identity_environment,
):

    first = validation.validate_building_identity(
        valid_request
    )

    second = validation.validate_building_identity(
        valid_request
    )

    assert first == second

    assert identity_environment["reader"].call_count == 2
