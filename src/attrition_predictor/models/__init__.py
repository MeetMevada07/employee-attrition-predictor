"""Model training, evaluation, inference, and SHAP explainability."""

from attrition_predictor.models.evaluate import (
    compute_classification_metrics,
    generate_eda_charts,
    generate_evaluation_charts,
    generate_model_comparison_chart,
    optimize_decision_threshold,
)
from attrition_predictor.models.explain import AttritionExplainer
from attrition_predictor.models.predict import AttritionPredictor
from attrition_predictor.models.train import train_and_evaluate

__all__ = [
    "AttritionExplainer",
    "AttritionPredictor",
    "compute_classification_metrics",
    "generate_eda_charts",
    "generate_evaluation_charts",
    "generate_model_comparison_chart",
    "optimize_decision_threshold",
    "train_and_evaluate",
]
