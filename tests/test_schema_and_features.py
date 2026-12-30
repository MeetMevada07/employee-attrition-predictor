"""Unit tests for data validation, schema enforcement, and leak-free feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from attrition_predictor.config import (
    CONSTANT_DROP_COLUMNS,
    ENGINEERED_FEATURES,
    RAW_FEATURE_COLUMNS,
)
from attrition_predictor.data.features import AttritionFeatureEngineer, build_preprocessor
from attrition_predictor.data.loader import load_dataset, validate_raw_dataframe


def test_validate_raw_dataframe_drops_constant_columns(sample_df: pd.DataFrame) -> None:
    cleaned = validate_raw_dataframe(sample_df, require_target=True)
    for col in CONSTANT_DROP_COLUMNS:
        assert col not in cleaned.columns
    for col in RAW_FEATURE_COLUMNS:
        assert col in cleaned.columns


def test_validate_raw_dataframe_rejects_missing_columns(sample_df: pd.DataFrame) -> None:
    broken = sample_df.drop(columns=["MonthlyIncome"])
    with pytest.raises(ValueError, match="MonthlyIncome"):
        validate_raw_dataframe(broken, require_target=True)


def test_validate_raw_dataframe_rejects_unknown_category(sample_df: pd.DataFrame) -> None:
    bad = sample_df.copy()
    bad.loc[0, "OverTime"] = "Always"
    with pytest.raises(ValueError, match="OverTime"):
        validate_raw_dataframe(bad, require_target=True)


def test_load_dataset_binary_target(synthetic_csv_path) -> None:
    X, y = load_dataset(csv_path=synthetic_csv_path)
    assert list(X.columns) == list(RAW_FEATURE_COLUMNS)
    assert set(y.unique()).issubset({0, 1})
    assert len(X) == len(y) == 300


def test_feature_engineer_is_stateless_and_deterministic(sample_df: pd.DataFrame) -> None:
    X_raw = sample_df[list(RAW_FEATURE_COLUMNS)]
    eng = AttritionFeatureEngineer().fit(X_raw)

    batch_out = eng.transform(X_raw)
    single_out = eng.transform(X_raw.iloc[[5]])

    for feat in ENGINEERED_FEATURES:
        assert feat in batch_out.columns
        assert np.isclose(batch_out.iloc[5][feat], single_out.iloc[0][feat])


def test_preprocessor_handles_numeric_and_categorical_cleanly(sample_df: pd.DataFrame) -> None:
    X_raw = sample_df[list(RAW_FEATURE_COLUMNS)]
    X_eng = AttritionFeatureEngineer().fit_transform(X_raw)
    prep = build_preprocessor()
    X_transformed = prep.fit_transform(X_eng)

    assert not np.isnan(X_transformed).any()
    assert X_transformed.shape[0] == len(X_raw)
    assert X_transformed.shape[1] > len(RAW_FEATURE_COLUMNS)
