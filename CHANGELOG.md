# Changelog

All notable changes to this project are documented in this file.

## [2.0.0] - 2026-12-30

### Added
- Modular Python package layout under `src/attrition_predictor/` with typed configuration, data loader, feature engineering, training, evaluation, SHAP explainability, CLI, FastAPI REST API, and upgraded Streamlit dashboard.
- Stateless `AttritionFeatureEngineer` generating 9 domain-specific HR ratios and interaction flags inside the serialized scikit-learn pipeline.
- Leak-free 5-fold Stratified Cross-Validation benchmarking across Logistic Regression, Random Forest, Class-Weighted XGBoost, and In-Fold SMOTE XGBoost.
- Out-of-fold decision threshold optimization targeting minority-class recall (`F2` subject to minimum precision floor).
- FastAPI service (`/health`, `/model-info`, `/predict`, `/predict/batch`) with Pydantic v2 schema validation.
- Multi-tab Streamlit UI exposing all 30 features, profile presets, What-If retention simulator, batch CSV scoring, and model card insights.
- Comprehensive `pytest` test suite, `Dockerfile`, `Makefile`, `pyproject.toml`, pre-commit hooks, GitHub Actions CI, and repository governance documentation.

### Fixed
- Eliminated CV data leakage caused by running `GridSearchCV` after global `SMOTE` oversampling.
- Eliminated train/serve skew in `app.py` where 10 features (including `PerformanceRating`, `Education`, `RelationshipSatisfaction`, `TotalWorkingYears`) were previously hardcoded to `0`.
- Fixed off-by-one bar-label coordinates in `eda_plots.png` and duplicate AUC legend text in `model_evaluation.png`.
- Replaced fragile hardcoded `LabelEncoder` integer maps with an end-to-end `ColumnTransformer` + `OneHotEncoder(handle_unknown="ignore")`.
