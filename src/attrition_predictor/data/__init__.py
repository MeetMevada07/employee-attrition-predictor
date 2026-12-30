"""Data loading, schema validation, and domain feature engineering."""

from attrition_predictor.data.features import AttritionFeatureEngineer, build_preprocessor
from attrition_predictor.data.loader import (
    download_ibm_hr_dataset,
    generate_synthetic_ibm_dataset,
    load_dataset,
    validate_raw_dataframe,
)

__all__ = [
    "AttritionFeatureEngineer",
    "build_preprocessor",
    "download_ibm_hr_dataset",
    "generate_synthetic_ibm_dataset",
    "load_dataset",
    "validate_raw_dataframe",
]
