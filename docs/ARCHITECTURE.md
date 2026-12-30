# Architecture Overview

## End-to-End ML System Design

The repository separates **data validation & domain engineering**, **leak-free model training**, **local & global SHAP explainability**, and **multi-surface inference** (CLI, FastAPI, Streamlit).

```mermaid
flowchart LR
    A["Raw CSV (30 IBM HR Features)"] --> B["Schema Validator & Loader"]
    B --> C["Stratified Train / Holdout Split (80/20)"]
    C --> D["AttritionFeatureEngineer (9 Stateless HR Ratios)"]
    D --> E["ColumnTransformer (Median/Mode Impute + Scale + OneHot)"]
    E --> F["5-Fold Stratified CV Benchmark\n(LogReg / RandomForest / XGBoost Weighted / XGBoost In-Fold SMOTE)"]
    F --> G["Out-of-Fold Threshold Optimizer (F2 with Precision Floor)"]
    G --> H["Serialized Bundle\n(attrition_pipeline.joblib + model_metadata.json)"]
    H --> I["FastAPI Service (/predict, /predict/batch)"]
    H --> J["Streamlit Intelligence Dashboard + What-If Simulator"]
    H --> K["SHAP Logical Aggregator (TreeExplainer / LinearExplainer)"]
```

## Key Engineering Guarantees

1. **Zero Data Leakage**:
   - Train/test split occurs prior to any imputation, scaling, encoding, or resampling.
   - Cross-validation benchmarking wraps preprocessing and optional `SMOTE` inside `imblearn.pipeline.Pipeline`, ensuring synthetic samples never leak across validation folds.
   - Decision thresholds are tuned strictly on out-of-fold training probabilities (`cross_val_predict`), never on the test set.

2. **Zero Train/Serve Skew**:
   - All 30 raw IBM HR features are validated identically in training, CLI, FastAPI (`EmployeeProfile`), and Streamlit.
   - Feature engineering (`AttritionFeatureEngineer`) lives inside the serialized pipeline bundle alongside training-set defaults.

3. **Human-Readable SHAP Attribution**:
   - Raw SHAP values across one-hot dummy columns are summed back to the logical feature level (`JobRole`, `Department`, `OverTime`, etc.), preserving SHAP local accuracy while showing readable labels in waterfall plots and API responses.
