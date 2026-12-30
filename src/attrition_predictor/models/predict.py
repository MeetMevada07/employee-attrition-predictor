"""Production inference wrapper combining schema normalization, scoring, and SHAP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from attrition_predictor.config import (
    DEFAULT_FEATURE_VALUES,
    RAW_FEATURE_COLUMNS,
    AppConfig,
    load_config,
)
from attrition_predictor.models.explain import AttritionExplainer


class AttritionPredictor:
    """Thread-safe prediction & explainability service backed by a serialized pipeline bundle."""

    def __init__(self, bundle: dict[str, Any]) -> None:
        self.bundle = bundle
        self.pipeline = bundle["pipeline"]
        self.raw_features: list[str] = list(bundle.get("raw_features", RAW_FEATURE_COLUMNS))
        self.feature_defaults: dict[str, Any] = dict(
            bundle.get("feature_defaults", DEFAULT_FEATURE_VALUES)
        )
        self.operating_threshold: float = float(bundle.get("operating_threshold", 0.50))
        self.risk_thresholds: dict[str, float] = dict(
            bundle.get("risk_thresholds", {"low_max": 0.30, "high_min": 0.60})
        )
        self.metadata: dict[str, Any] = dict(bundle.get("metadata", {}))
        self.explainer = AttritionExplainer(
            self.pipeline,
            background_X=bundle.get("background_X"),
        )

    @classmethod
    def from_artifact(
        cls,
        model_path: Path | str | None = None,
        config: AppConfig | None = None,
    ) -> AttritionPredictor:
        """Load serialized model bundle from disk."""
        cfg = config or load_config()
        resolved = (
            Path(model_path)
            if model_path
            else cfg.resolve_path(cfg.artifacts.model_dir) / cfg.artifacts.model_filename
        )
        if not resolved.exists():
            raise FileNotFoundError(
                f"Model artifact not found at '{resolved}'. Run 'attrition train' first."
            )
        bundle = joblib.load(resolved)
        return cls(bundle)

    def _classify_risk_tier(self, probability: float) -> str:
        low_max = float(self.risk_thresholds.get("low_max", 0.30))
        high_min = float(self.risk_thresholds.get("high_min", 0.60))
        if probability >= high_min:
            return "HIGH"
        if probability >= low_max:
            return "MODERATE"
        return "LOW"

    def prepare_dataframe(self, records: list[dict[str, Any]]) -> pd.DataFrame:
        """Normalize incoming records into an aligned DataFrame using training defaults for missing keys."""
        if not records:
            raise ValueError("At least one employee record is required.")

        normalized: list[dict[str, Any]] = []
        for record in records:
            row = {col: record.get(col, self.feature_defaults[col]) for col in self.raw_features}
            normalized.append(row)

        return pd.DataFrame(normalized)[self.raw_features]

    def predict_one(self, employee: dict[str, Any], top_n: int = 5) -> dict[str, Any]:
        """Predict attrition probability, risk tier, decision, and top SHAP drivers."""
        df = self.prepare_dataframe([employee])
        proba = float(self.pipeline.predict_proba(df)[0, 1])
        risk_pct = round(proba * 100.0, 2)
        predicted_leave = proba >= self.operating_threshold
        shap_result = self.explainer.explain_single(df, top_n=top_n)

        return {
            "attrition_probability": round(proba, 4),
            "attrition_risk_percent": risk_pct,
            "risk_tier": self._classify_risk_tier(proba),
            "predicted_attrition": "Yes" if predicted_leave else "No",
            "operating_threshold": self.operating_threshold,
            "top_factors": [
                {
                    "feature": factor.feature,
                    "value": factor.value,
                    "shap_value": round(factor.shap_value, 4),
                    "direction": factor.direction,
                }
                for factor in shap_result["top_factors"]
            ],
            "explanation": shap_result["explanation"],
            "base_value": shap_result["base_value"],
        }

    def predict_batch(self, df_input: pd.DataFrame) -> pd.DataFrame:
        """Run vectorized batch prediction across a DataFrame of employee profiles."""
        records = df_input.to_dict(orient="records")
        df_prepared = self.prepare_dataframe(records)
        probas = np.asarray(self.pipeline.predict_proba(df_prepared)[:, 1], dtype=float)

        out = df_input.copy()
        out["attrition_probability"] = np.round(probas, 4)
        out["attrition_risk_percent"] = np.round(probas * 100.0, 2)
        out["risk_tier"] = [self._classify_risk_tier(float(p)) for p in probas]
        out["predicted_attrition"] = np.where(probas >= self.operating_threshold, "Yes", "No")
        return out
