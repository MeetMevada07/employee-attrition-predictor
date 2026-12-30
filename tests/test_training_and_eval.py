"""End-to-end tests for training, cross-validation benchmarking, and metrics."""

from __future__ import annotations

import numpy as np

from attrition_predictor.models.evaluate import (
    compute_classification_metrics,
    optimize_decision_threshold,
)


def test_training_produces_valid_metadata(trained_test_artifacts) -> None:
    model_path, metadata = trained_test_artifacts
    assert model_path.exists()
    assert metadata["dataset"]["raw_feature_count"] == 30
    assert len(metadata["cv_benchmark"]) == 4

    test_metrics = metadata["test_metrics_at_operating_threshold"]
    assert 0.50 <= test_metrics["roc_auc"] <= 1.0
    assert 0.0 < test_metrics["pr_auc"] <= 1.0
    assert 0.15 <= metadata["operating_threshold"] <= 0.85


def test_optimize_decision_threshold_respects_bounds() -> None:
    rng = np.random.default_rng(42)
    y_true = np.array([0] * 80 + [1] * 20)
    y_proba = np.where(y_true == 1, rng.uniform(0.45, 0.95, 100), rng.uniform(0.05, 0.55, 100))

    t = optimize_decision_threshold(y_true, y_proba, metric="f2", min_precision_floor=0.35)
    assert 0.15 <= t <= 0.85

    metrics = compute_classification_metrics(y_true, y_proba, threshold=t)
    assert metrics["precision"] >= 0.35
    assert metrics["recall"] > 0.0
