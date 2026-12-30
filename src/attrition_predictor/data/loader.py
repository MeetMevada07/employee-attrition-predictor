"""Dataset acquisition, schema validation, and synthetic fallback generation."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from attrition_predictor.config import (
    CATEGORICAL_CATEGORIES,
    CONSTANT_DROP_COLUMNS,
    POSITIVE_LABEL,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    AppConfig,
    load_config,
)

logger = logging.getLogger("attrition_predictor.data.loader")


def validate_raw_dataframe(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Validate IBM HR schema, drop constant/ID columns, and return clean feature copy."""
    if df.empty:
        raise ValueError("Input dataframe is empty.")

    missing = [col for col in RAW_FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    if require_target and TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column '{TARGET_COLUMN}'.")

    cleaned = df.copy()
    cols_to_drop = [col for col in CONSTANT_DROP_COLUMNS if col in cleaned.columns]
    if cols_to_drop:
        cleaned = cleaned.drop(columns=cols_to_drop)

    for cat_col, allowed in CATEGORICAL_CATEGORIES.items():
        observed = set(cleaned[cat_col].dropna().astype(str).unique())
        unexpected = observed - set(allowed)
        if unexpected:
            raise ValueError(
                f"Unexpected categorical values in '{cat_col}': {sorted(unexpected)}. "
                f"Allowed values: {allowed}."
            )

    return cleaned


def load_dataset(
    csv_path: Path | str | None = None,
    config: AppConfig | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load the IBM HR CSV and return (X, y) with binary integer target."""
    cfg = config or load_config()
    path = Path(csv_path) if csv_path else cfg.resolve_path(cfg.data.raw_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Run 'attrition download-data' first."
        )

    df = pd.read_csv(path)
    cleaned = validate_raw_dataframe(df, require_target=True)

    target_series = cleaned[TARGET_COLUMN]
    if target_series.dtype == object or str(target_series.dtype) == "str":
        y = (target_series.astype(str).str.strip() == POSITIVE_LABEL).astype(int)
    else:
        y = target_series.astype(int)

    X = cleaned[list(RAW_FEATURE_COLUMNS)].copy()
    return X, y


def download_ibm_hr_dataset(
    output_path: Path | str | None = None,
    config: AppConfig | None = None,
) -> Path:
    """Download the public IBM HR Attrition CSV from configured mirrors and validate it."""
    cfg = config or load_config()
    target_path = Path(output_path) if output_path else cfg.resolve_path(cfg.data.raw_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    errors: list[str] = []
    for url in cfg.data.mirror_urls:
        try:
            logger.info("Downloading IBM HR dataset from %s", url)
            urllib.request.urlretrieve(url, target_path)
            df = pd.read_csv(target_path)
            validate_raw_dataframe(df, require_target=True)
            logger.info(
                "Dataset validated and saved to %s (%d rows, %d columns)",
                target_path,
                df.shape[0],
                df.shape[1],
            )
            return target_path
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{url} -> {exc}")
            logger.warning("Mirror failed (%s): %s", url, exc)

    raise RuntimeError("Failed to download dataset from all mirrors:\n" + "\n".join(errors))


def generate_synthetic_ibm_dataset(
    n_samples: int = 600,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic, schema-valid synthetic IBM HR dataset for testing & CI."""
    rng = np.random.default_rng(random_state)

    age = rng.integers(18, 61, size=n_samples)
    total_working_years = np.clip(age - rng.integers(18, 26, size=n_samples), 0, 40)
    years_at_company = np.clip(
        (total_working_years * rng.uniform(0.1, 1.0, size=n_samples)).astype(int), 0, 40
    )
    years_in_current_role = np.clip(
        (years_at_company * rng.uniform(0.2, 1.0, size=n_samples)).astype(int), 0, 18
    )
    years_since_last_promotion = np.clip(
        (years_at_company * rng.uniform(0.0, 0.7, size=n_samples)).astype(int), 0, 15
    )
    years_with_curr_manager = np.clip(
        (years_at_company * rng.uniform(0.2, 1.0, size=n_samples)).astype(int), 0, 17
    )

    job_level = np.clip(1 + total_working_years // 8 + rng.integers(0, 2, size=n_samples), 1, 5)
    monthly_income = np.clip(
        (job_level * 2800 + rng.normal(600, 900, size=n_samples)).astype(int), 1009, 19999
    )

    overtime = rng.choice(["No", "Yes"], size=n_samples, p=[0.72, 0.28])
    job_satisfaction = rng.integers(1, 5, size=n_samples)
    env_satisfaction = rng.integers(1, 5, size=n_samples)
    rel_satisfaction = rng.integers(1, 5, size=n_samples)
    job_involvement = rng.integers(1, 5, size=n_samples)
    work_life_balance = rng.integers(1, 5, size=n_samples)
    stock_option_level = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.43, 0.40, 0.11, 0.06])
    distance_from_home = rng.integers(1, 30, size=n_samples)
    business_travel = rng.choice(
        list(CATEGORICAL_CATEGORIES["BusinessTravel"]), size=n_samples, p=[0.10, 0.71, 0.19]
    )
    department = rng.choice(
        list(CATEGORICAL_CATEGORIES["Department"]), size=n_samples, p=[0.05, 0.65, 0.30]
    )
    education_field = rng.choice(list(CATEGORICAL_CATEGORIES["EducationField"]), size=n_samples)
    gender = rng.choice(list(CATEGORICAL_CATEGORIES["Gender"]), size=n_samples, p=[0.40, 0.60])
    job_role = rng.choice(list(CATEGORICAL_CATEGORIES["JobRole"]), size=n_samples)
    marital_status = rng.choice(
        list(CATEGORICAL_CATEGORIES["MaritalStatus"]), size=n_samples, p=[0.22, 0.46, 0.32]
    )
    perf_rating = rng.choice([3, 4], size=n_samples, p=[0.85, 0.15])
    pct_hike = np.where(perf_rating == 4, rng.integers(20, 26, size=n_samples), rng.integers(11, 20, size=n_samples))

    # Realistic log-odds signal matching IBM HR drivers (for realistic test assertions)
    logit = (
        -1.9
        + 1.35 * (overtime == "Yes").astype(float)
        - 0.38 * (job_satisfaction - 2.5)
        - 0.32 * (env_satisfaction - 2.5)
        - 0.45 * (stock_option_level > 0).astype(float)
        - 0.08 * years_at_company
        - 0.04 * (age - 35)
        + 0.03 * (distance_from_home - 10)
        + 0.55 * (marital_status == "Single").astype(float)
        - 0.00012 * (monthly_income - 5000)
        + rng.normal(0.0, 0.35, size=n_samples)
    )
    probs = 1.0 / (1.0 + np.exp(-logit))
    attrition = np.where(rng.random(n_samples) < probs, "Yes", "No")

    return pd.DataFrame(
        {
            "Age": age,
            "Attrition": attrition,
            "BusinessTravel": business_travel,
            "DailyRate": rng.integers(102, 1500, size=n_samples),
            "Department": department,
            "DistanceFromHome": distance_from_home,
            "Education": rng.integers(1, 6, size=n_samples),
            "EducationField": education_field,
            "EmployeeCount": np.ones(n_samples, dtype=int),
            "EmployeeNumber": np.arange(1, n_samples + 1, dtype=int),
            "EnvironmentSatisfaction": env_satisfaction,
            "Gender": gender,
            "HourlyRate": rng.integers(30, 101, size=n_samples),
            "JobInvolvement": job_involvement,
            "JobLevel": job_level,
            "JobRole": job_role,
            "JobSatisfaction": job_satisfaction,
            "MaritalStatus": marital_status,
            "MonthlyIncome": monthly_income,
            "MonthlyRate": rng.integers(2094, 27000, size=n_samples),
            "NumCompaniesWorked": rng.integers(0, 10, size=n_samples),
            "Over18": np.repeat("Y", n_samples),
            "OverTime": overtime,
            "PercentSalaryHike": pct_hike,
            "PerformanceRating": perf_rating,
            "RelationshipSatisfaction": rel_satisfaction,
            "StandardHours": np.full(n_samples, 80, dtype=int),
            "StockOptionLevel": stock_option_level,
            "TotalWorkingYears": total_working_years,
            "TrainingTimesLastYear": rng.integers(0, 7, size=n_samples),
            "WorkLifeBalance": work_life_balance,
            "YearsAtCompany": years_at_company,
            "YearsInCurrentRole": years_in_current_role,
            "YearsSinceLastPromotion": years_since_last_promotion,
            "YearsWithCurrManager": years_with_curr_manager,
        }
    )
