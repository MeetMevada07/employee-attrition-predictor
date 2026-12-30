"""SHAP explainability mapped cleanly back to human-readable HR features."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from attrition_predictor.config import CATEGORICAL_FEATURES


@dataclass
class FeatureContribution:
    """Single human-readable SHAP driver for an employee prediction."""

    feature: str
    value: Any
    shap_value: float
    direction: str


def _map_transformed_to_logical_feature(transformed_name: str) -> str:
    """Map ColumnTransformer output column names back to original logical feature names."""
    if transformed_name.startswith("num__"):
        return transformed_name.removeprefix("num__")
    if transformed_name.startswith("cat__"):
        stripped = transformed_name.removeprefix("cat__")
        for cat_col in CATEGORICAL_FEATURES:
            if stripped.startswith(f"{cat_col}_"):
                return cat_col
        return stripped
    return transformed_name


def _normalize_shap_values(raw_shap: Any, expected_value: Any) -> tuple[np.ndarray, float]:
    """Normalize SHAP outputs across TreeExplainer/LinearExplainer & SHAP versions."""
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[-1], dtype=float)
    else:
        arr = np.asarray(raw_shap, dtype=float)

    if arr.ndim == 3:
        arr = arr[:, :, -1]
    elif arr.ndim == 1:
        arr = arr.reshape(1, -1)

    exp_arr = np.asarray(expected_value, dtype=float).reshape(-1)
    base_val = float(exp_arr[-1])
    return arr, base_val


class AttritionExplainer:
    """Wrapper around SHAP that aggregates one-hot contributions into logical HR features."""

    def __init__(
        self,
        pipeline: Any,
        background_X: pd.DataFrame | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.feature_engineer = pipeline.named_steps["feature_engineer"]
        self.preprocessor = pipeline.named_steps["preprocessor"]
        self.classifier = pipeline.named_steps["classifier"]
        self.transformed_feature_names = list(self.preprocessor.get_feature_names_out())

        if hasattr(self.classifier, "feature_importances_") or hasattr(
            self.classifier, "get_booster"
        ):
            self.explainer: Any = shap.TreeExplainer(self.classifier)
        else:
            if background_X is None:
                raise ValueError("Linear models require background_X to initialize LinearExplainer.")
            bg_eng = self.feature_engineer.transform(background_X)
            bg_proc = self.preprocessor.transform(bg_eng)
            self.explainer = shap.LinearExplainer(self.classifier, bg_proc)

        # Precompute logical feature grouping index map
        self.logical_features: list[str] = []
        self._group_indices: dict[str, list[int]] = {}
        for idx, t_name in enumerate(self.transformed_feature_names):
            logical = _map_transformed_to_logical_feature(t_name)
            if logical not in self._group_indices:
                self._group_indices[logical] = []
                self.logical_features.append(logical)
            self._group_indices[logical].append(idx)

    def compute_logical_shap(
        self, X_raw: pd.DataFrame
    ) -> tuple[np.ndarray, float, pd.DataFrame]:
        """Compute SHAP matrix aggregated by logical feature alongside human-readable values."""
        X_eng = self.feature_engineer.transform(X_raw)
        X_proc = self.preprocessor.transform(X_eng)

        raw_shap = self.explainer.shap_values(X_proc)
        shap_matrix, base_val = _normalize_shap_values(raw_shap, self.explainer.expected_value)

        n_samples = X_eng.shape[0]
        agg_matrix = np.zeros((n_samples, len(self.logical_features)), dtype=float)

        for col_idx, feat_name in enumerate(self.logical_features):
            src_indices = self._group_indices[feat_name]
            agg_matrix[:, col_idx] = shap_matrix[:, src_indices].sum(axis=1)

        return agg_matrix, base_val, X_eng[self.logical_features]

    def explain_single(
        self, X_row: pd.DataFrame, top_n: int = 5
    ) -> dict[str, Any]:
        """Return structured top SHAP drivers and a SHAP Explanation object for one employee."""
        if len(X_row) != 1:
            raise ValueError("explain_single expects a DataFrame with exactly one row.")

        agg_matrix, base_val, X_display = self.compute_logical_shap(X_row)
        row_shap = agg_matrix[0]
        row_vals = X_display.iloc[0]

        contributions: list[FeatureContribution] = []
        for feat, val, s_val in zip(self.logical_features, row_vals.values, row_shap, strict=True):
            clean_val: Any
            if isinstance(val, (float, np.floating)):
                clean_val = round(float(val), 2)
            elif isinstance(val, (int, np.integer)):
                clean_val = int(val)
            else:
                clean_val = str(val)

            contributions.append(
                FeatureContribution(
                    feature=feat,
                    value=clean_val,
                    shap_value=float(s_val),
                    direction="Risk" if s_val > 0 else "Protective",
                )
            )

        contributions.sort(key=lambda c: abs(c.shap_value), reverse=True)

        explanation = shap.Explanation(
            values=row_shap,
            base_values=base_val,
            data=np.array([c for c in row_vals.values], dtype=object),
            feature_names=self.logical_features,
        )

        return {
            "base_value": base_val,
            "top_factors": contributions[:top_n],
            "all_factors": contributions,
            "explanation": explanation,
        }

    def generate_global_shap_charts(
        self,
        X_sample: pd.DataFrame,
        y_proba_sample: np.ndarray,
        output_dirs: list[Path],
    ) -> None:
        """Save global SHAP importance bar plot, beeswarm plot, and high-risk waterfall."""
        agg_matrix, base_val, X_display = self.compute_logical_shap(X_sample)

        # Convert categorical strings to category codes strictly for beeswarm colormap
        X_numeric_for_plot = X_display.copy()
        for col in X_numeric_for_plot.columns:
            if (
                X_numeric_for_plot[col].dtype == object
                or str(X_numeric_for_plot[col].dtype) == "str"
            ):
                X_numeric_for_plot[col] = pd.Categorical(X_numeric_for_plot[col]).codes

        # 1. Global SHAP Importance Bar Chart
        plt.figure(figsize=(9, 6))
        shap.summary_plot(
            agg_matrix,
            X_numeric_for_plot,
            feature_names=self.logical_features,
            plot_type="bar",
            max_display=15,
            show=False,
        )
        plt.title("Top 15 Attrition Drivers — Mean |SHAP Value|", fontsize=13, fontweight="bold")
        plt.tight_layout()
        for d in output_dirs:
            d.mkdir(parents=True, exist_ok=True)
            plt.savefig(d / "shap_importance.png", dpi=150, bbox_inches="tight")
        plt.close()

        # 2. Beeswarm Plot
        plt.figure(figsize=(9, 6))
        shap.summary_plot(
            agg_matrix,
            X_numeric_for_plot,
            feature_names=self.logical_features,
            max_display=15,
            show=False,
        )
        plt.title("SHAP Beeswarm — Feature Impact Direction", fontsize=13, fontweight="bold")
        plt.tight_layout()
        for d in output_dirs:
            plt.savefig(d / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
        plt.close()

        # 3. Waterfall Plot for Highest-Risk Employee in Sample
        high_idx = int(np.argmax(y_proba_sample))
        high_prob = float(y_proba_sample[high_idx] * 100.0)
        exp = shap.Explanation(
            values=agg_matrix[high_idx],
            base_values=base_val,
            data=X_display.iloc[high_idx].values,
            feature_names=self.logical_features,
        )
        plt.figure(figsize=(9, 6))
        shap.plots.waterfall(exp, max_display=10, show=False)
        plt.title(
            f"Local Explanation — High-Risk Profile ({high_prob:.1f}% Probability)",
            fontsize=12,
            fontweight="bold",
        )
        plt.tight_layout()
        for d in output_dirs:
            plt.savefig(d / "shap_waterfall.png", dpi=150, bbox_inches="tight")
        plt.close()
