"""Shared deterministic test fixtures using synthetic IBM-schema data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from attrition_predictor.config import AppConfig, ArtifactsConfig, DataConfig, TrainingConfig
from attrition_predictor.data.loader import generate_synthetic_ibm_dataset
from attrition_predictor.models.predict import AttritionPredictor
from attrition_predictor.models.train import train_and_evaluate


@pytest.fixture(scope="session")
def synthetic_csv_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write a deterministic 300-row IBM-schema synthetic CSV for fast offline tests."""
    tmp_dir = tmp_path_factory.mktemp("data")
    csv_path = tmp_dir / "synthetic_hr.csv"
    df = generate_synthetic_ibm_dataset(n_samples=300, random_state=42)
    df.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture(scope="session")
def trained_test_artifacts(
    tmp_path_factory: pytest.TempPathFactory,
    synthetic_csv_path: Path,
) -> tuple[Path, dict]:
    """Train a fast leak-free model bundle in a temporary directory for end-to-end tests."""
    base = tmp_path_factory.mktemp("artifacts")
    cfg = AppConfig(
        data=DataConfig(raw_path=str(synthetic_csv_path)),
        training=TrainingConfig(cv_folds=3, test_size=0.25, random_state=42),
        artifacts=ArtifactsConfig(
            model_dir=str(base / "models"),
            reports_dir=str(base / "reports"),
            docs_assets_dir=str(base / "assets"),
        ),
    )
    cfg_path = base / "test_config.yaml"
    import yaml

    cfg_path.write_text(yaml.safe_dump(cfg.model_dump()), encoding="utf-8")
    metadata = train_and_evaluate(
        csv_path=synthetic_csv_path,
        config_path=cfg_path,
        generate_charts=False,
    )
    model_path = base / "models" / cfg.artifacts.model_filename
    return model_path, metadata


@pytest.fixture(scope="session")
def test_predictor(trained_test_artifacts: tuple[Path, dict]) -> AttritionPredictor:
    """Load AttritionPredictor from temporary test artifacts."""
    model_path, _ = trained_test_artifacts
    return AttritionPredictor.from_artifact(model_path=model_path)


@pytest.fixture()
def sample_df() -> pd.DataFrame:
    """Small synthetic DataFrame for unit tests."""
    return generate_synthetic_ibm_dataset(n_samples=40, random_state=7)
