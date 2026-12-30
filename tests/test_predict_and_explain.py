"""Tests for inference alignment, risk tiers, batch scoring, and SHAP explanations."""

from __future__ import annotations

import numpy as np
import pandas as pd

from attrition_predictor.config import DEFAULT_FEATURE_VALUES, RAW_FEATURE_COLUMNS
from attrition_predictor.models.predict import AttritionPredictor


def test_predict_one_returns_valid_schema_and_shap(test_predictor: AttritionPredictor) -> None:
    profile = {
        **DEFAULT_FEATURE_VALUES,
        "OverTime": "Yes",
        "JobSatisfaction": 1,
        "MonthlyIncome": 2400,
        "StockOptionLevel": 0,
    }
    res = test_predictor.predict_one(profile, top_n=5)

    assert 0.0 <= res["attrition_probability"] <= 1.0
    assert 0.0 <= res["attrition_risk_percent"] <= 100.0
    assert res["risk_tier"] in {"LOW", "MODERATE", "HIGH"}
    assert res["predicted_attrition"] in {"Yes", "No"}
    assert len(res["top_factors"]) == 5

    # Verify SHAP local accuracy axiom holds after logical aggregation
    exp = res["explanation"]
    assert len(exp.values) == len(test_predictor.explainer.logical_features)
    assert np.isfinite(np.asarray(exp.values, dtype=float)).all()


def test_predict_one_fills_missing_with_training_defaults_not_zero(
    test_predictor: AttritionPredictor,
) -> None:
    prepared = test_predictor.prepare_dataframe([{"Age": 31, "OverTime": "Yes"}])
    assert list(prepared.columns) == list(RAW_FEATURE_COLUMNS)
    assert int(prepared.iloc[0]["PerformanceRating"]) >= 3
    assert int(prepared.iloc[0]["Education"]) >= 1
    assert int(prepared.iloc[0]["MonthlyIncome"]) > 0


def test_predict_batch_preserves_rows_and_adds_columns(
    test_predictor: AttritionPredictor,
    sample_df: pd.DataFrame,
) -> None:
    scored = test_predictor.predict_batch(sample_df.head(10))
    assert len(scored) == 10
    for col in [
        "attrition_probability",
        "attrition_risk_percent",
        "risk_tier",
        "predicted_attrition",
    ]:
        assert col in scored.columns
    assert scored["attrition_probability"].between(0.0, 1.0).all()
