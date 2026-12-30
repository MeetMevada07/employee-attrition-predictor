"""Stateless domain feature engineering and scikit-learn preprocessing pipeline."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from attrition_predictor.config import (
    CATEGORICAL_CATEGORIES,
    CATEGORICAL_FEATURES,
    ENGINEERED_FEATURES,
    NUMERIC_FEATURES,
    RAW_FEATURE_COLUMNS,
)


class AttritionFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add deterministic, row-wise HR domain features without data leakage.

    All transformations depend strictly on features within a single employee row,
    eliminating train/serve skew and cross-fold leakage.
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> AttritionFeatureEngineer:
        """Stateless fit method required by scikit-learn."""
        self.feature_names_in_ = list(RAW_FEATURE_COLUMNS)
        self.n_features_in_ = len(self.feature_names_in_)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Validate input columns and compute domain-engineered HR features."""
        df = X.copy()
        missing = [col for col in RAW_FEATURE_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required feature columns for transform: {missing}")

        df = df[list(RAW_FEATURE_COLUMNS)].copy()

        total_exp = df["TotalWorkingYears"].astype(float)
        tenure = df["YearsAtCompany"].astype(float)
        income = df["MonthlyIncome"].astype(float)
        job_level = np.maximum(df["JobLevel"].astype(float), 1.0)

        df["IncomePerYearExperience"] = income / (total_exp + 1.0)
        df["TenureRatio"] = tenure / (total_exp + 1.0)
        df["PromotionStagnationRatio"] = df["YearsSinceLastPromotion"].astype(float) / (
            tenure + 1.0
        )
        df["RoleStabilityRatio"] = df["YearsInCurrentRole"].astype(float) / (tenure + 1.0)
        df["ManagerStabilityRatio"] = df["YearsWithCurrManager"].astype(float) / (tenure + 1.0)
        df["AvgSatisfactionScore"] = (
            df["JobSatisfaction"].astype(float)
            + df["EnvironmentSatisfaction"].astype(float)
            + df["RelationshipSatisfaction"].astype(float)
            + df["WorkLifeBalance"].astype(float)
        ) / 4.0
        df["IncomeToJobLevelRatio"] = income / (job_level * 2500.0)
        df["OvertimeLowSatisfaction"] = (
            (df["OverTime"].astype(str) == "Yes") & (df["JobSatisfaction"].astype(float) <= 2.0)
        ).astype(int)
        df["EarlyCareerHighMobility"] = (
            (tenure <= 2.0) & (df["Age"].astype(float) <= 30.0)
        ).astype(int)

        return df

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return ordered output feature names."""
        return np.array([*RAW_FEATURE_COLUMNS, *ENGINEERED_FEATURES], dtype=object)


def build_preprocessor() -> ColumnTransformer:
    """Build a leak-free ColumnTransformer for numeric, engineered, and categorical columns."""
    all_numeric = [*NUMERIC_FEATURES, *ENGINEERED_FEATURES]
    categories = [list(CATEGORICAL_CATEGORIES[col]) for col in CATEGORICAL_FEATURES]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    categories=categories,
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float64,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, all_numeric),
            ("cat", categorical_pipe, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
