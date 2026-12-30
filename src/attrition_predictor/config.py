"""Configuration management and canonical IBM HR dataset schema."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "train_config.yaml"

TARGET_COLUMN = "Attrition"
POSITIVE_LABEL = "Yes"
CONSTANT_DROP_COLUMNS: tuple[str, ...] = (
    "EmployeeCount",
    "Over18",
    "StandardHours",
    "EmployeeNumber",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime",
)

NUMERIC_FEATURES: tuple[str, ...] = (
    "Age",
    "DailyRate",
    "DistanceFromHome",
    "Education",
    "EnvironmentSatisfaction",
    "HourlyRate",
    "JobInvolvement",
    "JobLevel",
    "JobSatisfaction",
    "MonthlyIncome",
    "MonthlyRate",
    "NumCompaniesWorked",
    "PercentSalaryHike",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
)

RAW_FEATURE_COLUMNS: tuple[str, ...] = tuple(sorted([*CATEGORICAL_FEATURES, *NUMERIC_FEATURES]))

ENGINEERED_FEATURES: tuple[str, ...] = (
    "IncomePerYearExperience",
    "TenureRatio",
    "PromotionStagnationRatio",
    "RoleStabilityRatio",
    "ManagerStabilityRatio",
    "AvgSatisfactionScore",
    "IncomeToJobLevelRatio",
    "OvertimeLowSatisfaction",
    "EarlyCareerHighMobility",
)

CATEGORICAL_CATEGORIES: dict[str, tuple[str, ...]] = {
    "BusinessTravel": ("Non-Travel", "Travel_Rarely", "Travel_Frequently"),
    "Department": ("Human Resources", "Research & Development", "Sales"),
    "EducationField": (
        "Human Resources",
        "Life Sciences",
        "Marketing",
        "Medical",
        "Other",
        "Technical Degree",
    ),
    "Gender": ("Female", "Male"),
    "JobRole": (
        "Healthcare Representative",
        "Human Resources",
        "Laboratory Technician",
        "Manager",
        "Manufacturing Director",
        "Research Director",
        "Research Scientist",
        "Sales Executive",
        "Sales Representative",
    ),
    "MaritalStatus": ("Divorced", "Married", "Single"),
    "OverTime": ("No", "Yes"),
}

DEFAULT_FEATURE_VALUES: dict[str, Any] = {
    "Age": 36,
    "BusinessTravel": "Travel_Rarely",
    "DailyRate": 802,
    "Department": "Research & Development",
    "DistanceFromHome": 7,
    "Education": 3,
    "EducationField": "Life Sciences",
    "EnvironmentSatisfaction": 3,
    "Gender": "Male",
    "HourlyRate": 66,
    "JobInvolvement": 3,
    "JobLevel": 2,
    "JobRole": "Research Scientist",
    "JobSatisfaction": 3,
    "MaritalStatus": "Married",
    "MonthlyIncome": 4919,
    "MonthlyRate": 14236,
    "NumCompaniesWorked": 2,
    "OverTime": "No",
    "PercentSalaryHike": 14,
    "PerformanceRating": 3,
    "RelationshipSatisfaction": 3,
    "StockOptionLevel": 1,
    "TotalWorkingYears": 10,
    "TrainingTimesLastYear": 3,
    "WorkLifeBalance": 3,
    "YearsAtCompany": 5,
    "YearsInCurrentRole": 3,
    "YearsSinceLastPromotion": 1,
    "YearsWithCurrManager": 3,
}


class DataConfig(BaseModel):
    """Dataset location and cleaning parameters."""

    raw_path: str = "data/raw/HR-Employee-Attrition.csv"
    mirror_urls: list[str] = Field(default_factory=list)
    target_column: str = TARGET_COLUMN
    positive_label: str = POSITIVE_LABEL
    drop_columns: list[str] = Field(default_factory=lambda: list(CONSTANT_DROP_COLUMNS))


class RiskThresholds(BaseModel):
    """Probability cutoffs defining HR risk tiers."""

    low_max: float = 0.30
    high_min: float = 0.60


class TrainingConfig(BaseModel):
    """Cross-validation, split, and threshold optimization settings."""

    test_size: float = 0.20
    random_state: int = 42
    cv_folds: int = 5
    primary_metric: str = "roc_auc"
    optimize_threshold_metric: str = "f2"
    min_precision_floor: float = 0.35
    risk_thresholds: RiskThresholds = Field(default_factory=RiskThresholds)


class ArtifactsConfig(BaseModel):
    """Output paths for models, metadata, and visual reports."""

    model_dir: str = "artifacts/models"
    reports_dir: str = "artifacts/reports"
    docs_assets_dir: str = "docs/assets"
    model_filename: str = "attrition_pipeline.joblib"
    metadata_filename: str = "model_metadata.json"
    metrics_filename: str = "evaluation_metrics.json"


class AppConfig(BaseModel):
    """Top-level project configuration."""

    data: DataConfig = Field(default_factory=DataConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    artifacts: ArtifactsConfig = Field(default_factory=ArtifactsConfig)

    def resolve_path(self, relative_or_abs: str | Path) -> Path:
        """Resolve a path relative to the repository root."""
        p = Path(relative_or_abs)
        return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(config_path: Path | str | None = None) -> AppConfig:
    """Load configuration from YAML, falling back to validated defaults."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        return AppConfig()
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return AppConfig.model_validate(raw)


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure consistent package-level logging."""
    logger = logging.getLogger("attrition_predictor")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
