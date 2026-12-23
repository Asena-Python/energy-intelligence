"""Unit tests for registered model feature schema validation."""

from types import SimpleNamespace

import pytest

from pipeline.feature_preparation import (
    validate_model_schema,
    FORBIDDEN_FEATURES,
    EXPECTED_CATEGORICAL_FEATURES,
)


pytestmark = pytest.mark.unit


@pytest.fixture
def schema_model(mock_forecaster):
    """Provide an isolated model schema without registry access."""

    return SimpleNamespace(
        feature_order=list(mock_forecaster.feature_order),
        numerical_features=list(
            mock_forecaster.numerical_features
        ),
        categorical_features=list(
            mock_forecaster.categorical_features
        ),
    )


def test_valid_model_schema(schema_model):

    features, numerical, categorical = (
        validate_model_schema(schema_model)
    )

    assert len(features) == 47
    assert len(numerical) == 43
    assert len(categorical) == 4

    assert features == schema_model.feature_order
    assert numerical == schema_model.numerical_features
    assert categorical == schema_model.categorical_features


def test_feature_groups_complete(schema_model):

    features, numerical, categorical = (
        validate_model_schema(schema_model)
    )

    assert set(numerical).isdisjoint(categorical)

    assert set(numerical).union(categorical) == set(features)


def test_expected_categorical_identities(schema_model):

    _, _, categorical = validate_model_schema(
        schema_model
    )

    assert tuple(categorical) == (
        EXPECTED_CATEGORICAL_FEATURES
    )


def test_no_forbidden_features(schema_model):

    features, _, _ = validate_model_schema(schema_model)

    assert FORBIDDEN_FEATURES.isdisjoint(features)


@pytest.mark.parametrize(
    "count",
    [0, 1, 46, 48, 57],
)
def test_invalid_model_feature_count(
    schema_model,
    count,
):

    schema_model.feature_order = [
        f"feature_{index}"
        for index in range(count)
    ]

    with pytest.raises(
        ValueError,
        match="Unexpected model feature count",
    ):

        validate_model_schema(schema_model)


@pytest.mark.parametrize(
    "position",
    [1, 10, 46],
)
def test_duplicate_model_features(
    schema_model,
    position,
):

    schema_model.feature_order[position] = (
        schema_model.feature_order[0]
    )

    with pytest.raises(
        ValueError,
        match="Duplicate model features",
    ):

        validate_model_schema(schema_model)


@pytest.mark.parametrize(
    "count",
    [0, 1, 42, 44],
)
def test_invalid_numerical_feature_count(
    schema_model,
    count,
):

    schema_model.numerical_features = [
        f"numerical_{index}"
        for index in range(count)
    ]

    with pytest.raises(
        ValueError,
        match="Unexpected numerical feature count",
    ):

        validate_model_schema(schema_model)


@pytest.mark.parametrize(
    "count",
    [0, 1, 3, 5],
)
def test_invalid_categorical_feature_count(
    schema_model,
    count,
):

    schema_model.categorical_features = [
        f"categorical_{index}"
        for index in range(count)
    ]

    with pytest.raises(
        ValueError,
        match="Unexpected categorical feature count",
    ):

        validate_model_schema(schema_model)


@pytest.mark.parametrize(
    "position",
    [0, 1, 2, 3],
)
def test_invalid_categorical_identity(
    schema_model,
    position,
):

    schema_model.categorical_features[position] = (
        "unexpected_category"
    )

    with pytest.raises(
        ValueError,
        match="Unexpected categorical feature identities",
    ):

        validate_model_schema(schema_model)


def test_invalid_categorical_order(schema_model):

    schema_model.categorical_features.reverse()

    with pytest.raises(
        ValueError,
        match="Unexpected categorical feature identities",
    ):

        validate_model_schema(schema_model)


@pytest.mark.parametrize(
    "categorical_feature",
    EXPECTED_CATEGORICAL_FEATURES,
)
def test_overlapping_feature_groups(
    schema_model,
    categorical_feature,
):

    schema_model.numerical_features[0] = (
        categorical_feature
    )

    with pytest.raises(
        ValueError,
        match="Overlapping feature groups",
    ):

        validate_model_schema(schema_model)


def test_incomplete_feature_groups(schema_model):

    schema_model.numerical_features[0] = (
        "unknown_numerical_feature"
    )

    with pytest.raises(
        ValueError,
        match="Incomplete model feature groups",
    ):

        validate_model_schema(schema_model)


def test_duplicate_numerical_features(schema_model):

    schema_model.numerical_features[1] = (
        schema_model.numerical_features[0]
    )

    with pytest.raises(
        ValueError,
        match="Incomplete model feature groups",
    ):

        validate_model_schema(schema_model)


@pytest.mark.parametrize(
    "forbidden_feature",
    sorted(FORBIDDEN_FEATURES),
)
def test_forbidden_model_feature(
    schema_model,
    forbidden_feature,
):

    original = schema_model.numerical_features[0]

    position = schema_model.feature_order.index(original)

    schema_model.feature_order[position] = (
        forbidden_feature
    )

    schema_model.numerical_features[0] = (
        forbidden_feature
    )

    with pytest.raises(
        ValueError,
        match="Forbidden model features detected",
    ):

        validate_model_schema(schema_model)


def test_tuple_schema_supported(schema_model):

    schema_model.feature_order = tuple(
        schema_model.feature_order
    )

    schema_model.numerical_features = tuple(
        schema_model.numerical_features
    )

    schema_model.categorical_features = tuple(
        schema_model.categorical_features
    )

    features, numerical, categorical = (
        validate_model_schema(schema_model)
    )

    assert isinstance(features, list)
    assert isinstance(numerical, list)
    assert isinstance(categorical, list)

    assert len(features) == 47


def test_schema_validation_preserves_feature_order(
    schema_model,
):

    schema_model.feature_order.reverse()

    expected = schema_model.feature_order.copy()

    features, _, _ = validate_model_schema(schema_model)

    assert features == expected


def test_schema_validation_does_not_mutate_model(
    schema_model,
):

    original_features = schema_model.feature_order.copy()

    original_numerical = (
        schema_model.numerical_features.copy()
    )

    original_categorical = (
        schema_model.categorical_features.copy()
    )

    validate_model_schema(schema_model)

    assert schema_model.feature_order == original_features

    assert (
        schema_model.numerical_features
        == original_numerical
    )

    assert (
        schema_model.categorical_features
        == original_categorical
    )


def test_returned_schema_lists_are_independent(
    schema_model,
):

    features, numerical, categorical = (
        validate_model_schema(schema_model)
    )

    features.clear()
    numerical.clear()
    categorical.clear()

    assert len(schema_model.feature_order) == 47

    assert len(schema_model.numerical_features) == 43

    assert len(schema_model.categorical_features) == 4


def test_schema_validation_deterministic(schema_model):

    first = validate_model_schema(schema_model)

    second = validate_model_schema(schema_model)

    assert first == second
