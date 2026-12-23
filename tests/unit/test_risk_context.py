"""Unit tests for historical risk inventory and context."""

import json
from datetime import date
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pipeline.config import (
    RISK_INVENTORY_PATH,
    RISK_ASSESSMENT_SCOPE,
)
from pipeline.risk_context import (
    REQUIRED_RISK_COLUMNS,
    RISK_INDICATORS,
    to_native_scalar,
    validate_risk_inventory,
    initialize_risk_inventory,
    get_historical_risk_context,
)


pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "value, expected, expected_type",
    [
        (None, None, type(None)),
        (pd.NA, None, type(None)),
        (pd.NaT, None, type(None)),
        (np.nan, None, type(None)),
        (np.float32(np.nan), None, type(None)),
        (True, True, bool),
        (False, False, bool),
        (np.bool_(True), True, bool),
        (10, 10, int),
        (np.int32(10), 10, int),
        (np.int64(10), 10, int),
        (np.uint64(10), 10, int),
        (1.5, 1.5, float),
        (np.float32(1.5), 1.5, float),
        (np.float64(1.5), 1.5, float),
        ("Critical", "Critical", str),
        ("", "", str),
    ],
)
def test_native_scalar(value, expected, expected_type):
    result = to_native_scalar(value)
    assert result == expected
    assert type(result) is expected_type


@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_infinite_native_scalar(value):
    with pytest.raises(ValueError, match="Non-finite risk value"):
        to_native_scalar(value)


@pytest.mark.parametrize(
    "value",
    [date(2017, 10, 1), pd.Timestamp("2017-10-01"), complex(1, 2)],
)
def test_unsupported_native_scalar(value):
    with pytest.raises(TypeError, match="Unsupported risk value type"):
        to_native_scalar(value)


def test_valid_inventory(synthetic_risk_inventory):
    summary = validate_risk_inventory(synthetic_risk_inventory)

    assert summary["total_buildings"] == 6
    assert summary["total_sites"] == 1
    assert summary["scored_buildings"] == 4
    assert summary["unscored_buildings"] == 2
    assert summary["risk_scoring_coverage_pct"] == pytest.approx(
        4 / 6 * 100
    )


@pytest.mark.parametrize("value", [None, [], {}, 123, "inventory"])
def test_invalid_inventory_type(value):
    with pytest.raises(TypeError, match="Risk inventory must be a DataFrame"):
        validate_risk_inventory(value)


def test_empty_inventory(synthetic_risk_inventory):
    with pytest.raises(ValueError, match="Risk inventory cannot be empty"):
        validate_risk_inventory(synthetic_risk_inventory.iloc[:0])


def test_duplicate_inventory_columns(synthetic_risk_inventory):
    data = pd.concat(
        [
            synthetic_risk_inventory,
            synthetic_risk_inventory[["building_id"]],
        ],
        axis=1,
    )

    with pytest.raises(ValueError, match="Duplicate risk inventory columns"):
        validate_risk_inventory(data)


@pytest.mark.parametrize("column", REQUIRED_RISK_COLUMNS)
def test_missing_risk_columns(synthetic_risk_inventory, column):
    with pytest.raises(ValueError, match="Missing risk columns"):
        validate_risk_inventory(
            synthetic_risk_inventory.drop(columns=column)
        )


@pytest.mark.parametrize(
    "column",
    ["building_id", "site_id", "primaryspaceusage"],
)
@pytest.mark.parametrize("value", [None, "", "   "])
def test_invalid_risk_identity(
    synthetic_risk_inventory, column, value
):
    data = synthetic_risk_inventory.copy()
    data.loc[0, column] = value

    with pytest.raises(ValueError, match="Invalid risk identity"):
        validate_risk_inventory(data)


def test_duplicate_building_identity(synthetic_risk_inventory):
    data = pd.concat(
        [
            synthetic_risk_inventory,
            synthetic_risk_inventory.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="Duplicate building identifiers"):
        validate_risk_inventory(data)


@pytest.mark.parametrize(
    "column",
    [
        "composite_risk_score",
        "structural_risk_score",
        "operational_risk_score",
    ],
)
@pytest.mark.parametrize("value", [-1.0, 100.01, np.inf, -np.inf])
def test_invalid_score_range(
    synthetic_risk_inventory, column, value
):
    data = synthetic_risk_inventory.copy()
    data.loc[0, column] = value

    message = (
        "Non-finite risk scores"
        if np.isinf(value)
        else "Risk scores outside range"
    )

    with pytest.raises(ValueError, match=message):
        validate_risk_inventory(data)


@pytest.mark.parametrize("value", [0.0, 100.0])
def test_score_boundaries(synthetic_risk_inventory, value):
    data = synthetic_risk_inventory.copy()

    for column in [
        "composite_risk_score",
        "structural_risk_score",
        "operational_risk_score",
    ]:
        data.loc[0, column] = value

    summary = validate_risk_inventory(data)
    assert summary["scored_buildings"] == 4


@pytest.mark.parametrize(
    "row, column, value, message",
    [
        (0, "risk_assessment_status", "Not Evaluated",
         "Invalid scored assessment status"),
        (4, "risk_assessment_status", "Complete Assessment",
         "Invalid unscored assessment status"),
        (0, "inspection_priority", "Unknown",
         "Invalid scored inspection priority"),
        (4, "inspection_priority", "Low",
         "Invalid unscored inspection priority"),
        (0, "global_risk_rank", np.nan,
         "Scored buildings require global ranks"),
        (4, "global_risk_rank", 5,
         "Unscored buildings cannot have global ranks"),
    ],
)
def test_inventory_assessment_consistency(
    synthetic_risk_inventory, row, column, value, message
):
    data = synthetic_risk_inventory.copy()
    data.loc[row, column] = value

    with pytest.raises(ValueError, match=message):
        validate_risk_inventory(data)


@pytest.mark.parametrize("scored", [True, False])
def test_inventory_coverage_extremes(
    synthetic_risk_inventory, scored
):
    mask = synthetic_risk_inventory["composite_risk_score"].notna()
    data = synthetic_risk_inventory.loc[
        mask if scored else ~mask
    ]

    summary = validate_risk_inventory(data)
    assert summary["risk_scoring_coverage_pct"] == (
        100.0 if scored else 0.0
    )


def test_inventory_initialization(synthetic_risk_inventory):
    with patch(
        "pipeline.risk_context.load_risk_inventory",
        return_value=synthetic_risk_inventory,
    ) as loader:
        result = initialize_risk_inventory()

        loader.assert_called_once_with(RISK_INVENTORY_PATH)
        assert result is synthetic_risk_inventory


def test_inventory_initialization_failure():
    with patch(
        "pipeline.risk_context.load_risk_inventory",
        side_effect=FileNotFoundError("Inventory unavailable"),
    ):
        with pytest.raises(FileNotFoundError):
            initialize_risk_inventory()


def test_invalid_loaded_inventory():
    with patch(
        "pipeline.risk_context.load_risk_inventory",
        return_value=pd.DataFrame(),
    ):
        with pytest.raises(ValueError, match="Risk inventory cannot be empty"):
            initialize_risk_inventory()


@pytest.mark.parametrize(
    "row, priority, score, rank, status",
    [
        (0, "Critical", 65, 1, "Complete Assessment"),
        (1, "High", 20, 2, "Complete Assessment"),
        (2, "Moderate", 9, 3, "Partial Assessment"),
        (3, "Low", 3, 4, "Complete Assessment"),
        (4, "Insufficient Data", None, None, "Insufficient Data"),
        (5, "Not Evaluated", None, None, "Not Evaluated"),
    ],
)
def test_historical_risk_context(
    synthetic_risk_inventory,
    valid_request,
    row, priority, score, rank, status,
):
    request = replace(
        valid_request,
        building_id=synthetic_risk_inventory.iloc[row]["building_id"],
    )

    context = get_historical_risk_context(
        request, synthetic_risk_inventory
    )

    assert context["building"]["building_id"] == request.building_id
    assert context["building"]["site_id"] == request.site_id

    assessment = context["assessment"]

    assert assessment["scope"] == RISK_ASSESSMENT_SCOPE
    assert assessment["assessment_status"] == status
    assert assessment["inspection_priority"] == priority
    assert assessment["risk_score_available"] == (score is not None)

    assert context["scores"]["composite_risk_score"] == score
    assert context["scores"]["score_scale_min"] == 0
    assert context["scores"]["score_scale_max"] == 100
    assert context["ranking"]["global_risk_rank"] == rank

    assert set(context["historical_indicators"]) == set(RISK_INDICATORS)

    assert json.loads(
        json.dumps(context, allow_nan=False)
    ) == context


def test_unknown_risk_building(
    synthetic_risk_inventory, valid_request
):
    request = replace(
        valid_request, building_id="Unknown_Building"
    )

    with pytest.raises(ValueError, match="Unknown risk building"):
        get_historical_risk_context(request, synthetic_risk_inventory)


def test_risk_site_mismatch(
    synthetic_risk_inventory, valid_request
):
    request = replace(valid_request, site_id="Wrong_Site")

    with pytest.raises(ValueError, match="Risk inventory site identity mismatch"):
        get_historical_risk_context(request, synthetic_risk_inventory)


def test_invalid_risk_request(synthetic_risk_inventory):
    with pytest.raises(TypeError):
        get_historical_risk_context(None, synthetic_risk_inventory)


def test_primary_risk_driver(
    synthetic_risk_inventory, valid_request
):
    context = get_historical_risk_context(
        valid_request, synthetic_risk_inventory
    )

    drivers = context["risk_drivers"]["top_drivers"]

    assert len(drivers) == 1
    assert drivers[0]["position"] == "primary"
    assert drivers[0]["indicator"] == "anomaly_rate_pct"
    assert drivers[0]["risk_contribution"] == pytest.approx(39)


def test_three_risk_drivers(
    synthetic_risk_inventory, valid_request
):
    data = synthetic_risk_inventory.copy()

    data.loc[0, "secondary_risk_driver"] = "Secondary Driver"
    data.loc[0, "secondary_risk_indicator"] = "critical_rate_pct"
    data.loc[0, "secondary_risk_contribution"] = 15.0

    data.loc[0, "tertiary_risk_driver"] = "Tertiary Driver"
    data.loc[0, "tertiary_risk_indicator"] = "eda_eui_ratio"
    data.loc[0, "tertiary_risk_contribution"] = 11.0

    context = get_historical_risk_context(valid_request, data)

    assert [
        driver["position"]
        for driver in context["risk_drivers"]["top_drivers"]
    ] == ["primary", "secondary", "tertiary"]


@pytest.mark.parametrize("value", [None, "", "   "])
def test_empty_risk_driver(
    synthetic_risk_inventory, valid_request, value
):
    data = synthetic_risk_inventory.copy()
    data.loc[0, "primary_risk_driver"] = value

    context = get_historical_risk_context(valid_request, data)

    assert context["risk_drivers"]["top_drivers"] == []


def test_historical_context_window_independence(
    synthetic_risk_inventory, valid_request
):
    other_request = replace(
        valid_request,
        start_date=date(2017, 11, 1),
        end_date=date(2017, 11, 7),
    )

    first = get_historical_risk_context(
        valid_request, synthetic_risk_inventory
    )
    second = get_historical_risk_context(
        other_request, synthetic_risk_inventory
    )

    assert first["requested_window"] != second["requested_window"]

    for key in [
        "scores",
        "ranking",
        "assessment",
        "historical_indicators",
        "risk_drivers",
        "assessment_quality",
    ]:
        assert first[key] == second[key]


def test_risk_methodology(
    synthetic_risk_inventory, valid_request
):
    context = get_historical_risk_context(
        valid_request, synthetic_risk_inventory
    )

    methodology = context["methodology"]

    assert methodology["indicator_count"] == 7
    assert sum(methodology["group_weights"].values()) == pytest.approx(1)
    assert methodology["retrospective_assessment"] is True
    assert methodology["may_include_data_outside_requested_window"] is True

    for key in [
        "date_specific_risk_score",
        "risk_score_recalculated",
        "validated_failure_probability",
        "confirmed_fault_detection",
        "energy_savings_estimated",
    ]:
        assert methodology[key] is False


def test_risk_context_nonmutation_and_determinism(
    synthetic_risk_inventory, valid_request
):
    original = synthetic_risk_inventory.copy(deep=True)

    first = get_historical_risk_context(
        valid_request, synthetic_risk_inventory
    )
    second = get_historical_risk_context(
        valid_request, synthetic_risk_inventory
    )

    assert first == second

    pd.testing.assert_frame_equal(
        synthetic_risk_inventory, original
    )
