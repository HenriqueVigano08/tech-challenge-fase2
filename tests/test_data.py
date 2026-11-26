import pytest

from purchase_intention.data.cleaning import build_cleaning_pipeline
from purchase_intention.data.splitting import split_features_target, stratified_split
from purchase_intention.data.validation import (
    SchemaValidationError,
    validate_binary_target,
    validate_non_negative,
    validate_required_columns,
)


def test_missing_column_is_rejected(sessions):
    with pytest.raises(SchemaValidationError, match="PageValues"):
        validate_required_columns(sessions.drop(columns="PageValues"), ["PageValues"])


def test_non_binary_target_is_rejected(sessions):
    sessions["Revenue"] = sessions["Revenue"].astype(int)
    sessions.loc[0, "Revenue"] = 3
    with pytest.raises(SchemaValidationError):
        validate_binary_target(sessions, "Revenue")


def test_negative_values_are_rejected(sessions):
    sessions.loc[0, "BounceRates"] = -0.1
    with pytest.raises(SchemaValidationError, match="BounceRates"):
        validate_non_negative(sessions, ["BounceRates"])


def test_cleaning_drops_duplicates_and_casts_booleans(sessions, params):
    duplicated = sessions.iloc[[0, 0, 1]]
    clean = build_cleaning_pipeline(params.features, "Revenue")(duplicated)
    assert len(clean) == 2
    assert set(clean["Weekend"].unique()) <= {0, 1}


def test_cleaning_does_not_mutate_input(sessions, params):
    original = sessions.copy()
    build_cleaning_pipeline(params.features, "Revenue")(sessions)
    assert sessions.equals(original)


def test_stratified_split_keeps_class_ratio(sessions):
    sessions["Revenue"] = sessions["Revenue"].astype(int)
    train, test = stratified_split(sessions, "Revenue", test_size=0.25, seed=42)
    assert len(test) == 100
    assert abs(train["Revenue"].mean() - test["Revenue"].mean()) < 0.02


def test_split_features_target_orders_columns(sessions, params):
    X, y = split_features_target(sessions, params.features.all_columns, "Revenue")
    assert list(X.columns) == params.features.all_columns
    assert y.dtype.kind == "i"
