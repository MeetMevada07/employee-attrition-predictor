"""Leak-free model benchmarking, cross-validation tuning, calibration, and artifact saving."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from attrition_predictor import __version__
from attrition_predictor.config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RAW_FEATURE_COLUMNS,
    AppConfig,
    load_config,
)
from attrition_predictor.data.features import AttritionFeatureEngineer, build_preprocessor
from attrition_predictor.data.loader import load_dataset
from attrition_predictor.models.evaluate import (
    compute_classification_metrics,
    generate_eda_charts,
    generate_evaluation_charts,
    generate_model_comparison_chart,
    optimize_decision_threshold,
)
from attrition_predictor.models.explain import AttritionExplainer

logger = logging.getLogger("attrition_predictor.models.train")


def _build_candidate_pipelines(
    scale_pos_weight: float,
    random_state: int,
) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """Create candidate leak-free pipelines and regularized hyperparameter grids."""
    logreg_pipe = Pipeline(
        steps=[
            ("feature_engineer", AttritionFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=random_state,
                ),
            ),
        ]
    )
    logreg_grid = {"classifier__C": [0.05, 0.1, 0.5, 1.0, 2.0]}

    rf_pipe = Pipeline(
        steps=[
            ("feature_engineer", AttritionFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=250,
                    class_weight="balanced_subsample",
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ]
    )
    rf_grid = {
        "classifier__max_depth": [6, 8, 12],
        "classifier__min_samples_leaf": [2, 4],
    }

    xgb_weighted_pipe = Pipeline(
        steps=[
            ("feature_engineer", AttritionFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                XGBClassifier(
                    eval_metric="logloss",
                    scale_pos_weight=scale_pos_weight,
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ]
    )
    xgb_grid = {
        "classifier__n_estimators": [120, 220],
        "classifier__max_depth": [2, 3, 4],
        "classifier__learning_rate": [0.03, 0.06],
        "classifier__min_child_weight": [3, 5],
        "classifier__subsample": [0.8],
        "classifier__colsample_bytree": [0.8],
        "classifier__reg_lambda": [2.0, 5.0],
    }

    xgb_smote_pipe = ImbPipeline(
        steps=[
            ("feature_engineer", AttritionFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            ("smote", SMOTE(random_state=random_state)),
            (
                "classifier",
                XGBClassifier(
                    eval_metric="logloss",
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ]
    )

    return {
        "Logistic Regression (Balanced)": (logreg_pipe, logreg_grid),
        "Random Forest (Balanced)": (rf_pipe, rf_grid),
        "XGBoost (Class-Weighted)": (xgb_weighted_pipe, xgb_grid),
        "XGBoost (In-Fold SMOTE)": (xgb_smote_pipe, xgb_grid),
    }


def _compute_feature_defaults(X_train: pd.DataFrame) -> dict[str, Any]:
    """Compute realistic training-set median/mode defaults for every raw feature."""
    defaults: dict[str, Any] = {}
    for col in RAW_FEATURE_COLUMNS:
        if col in CATEGORICAL_FEATURES:
            defaults[col] = str(X_train[col].mode().iloc[0])
        elif col in NUMERIC_FEATURES:
            defaults[col] = int(round(float(X_train[col].median())))
    return defaults


def train_and_evaluate(
    csv_path: Path | str | None = None,
    config_path: Path | str | None = None,
    generate_charts: bool = True,
) -> dict[str, Any]:
    """Execute end-to-end leak-free training, CV benchmarking, threshold tuning, and saving."""
    cfg = load_config(config_path)
    X, y = load_dataset(csv_path=csv_path, config=cfg)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.training.test_size,
        stratify=y,
        random_state=cfg.training.random_state,
    )

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = float(n_neg / max(n_pos, 1))

    cv = StratifiedKFold(
        n_splits=cfg.training.cv_folds,
        shuffle=True,
        random_state=cfg.training.random_state,
    )

    candidates = _build_candidate_pipelines(
        scale_pos_weight=scale_pos_weight,
        random_state=cfg.training.random_state,
    )

    benchmark_rows: list[dict[str, Any]] = []
    best_model_name = ""
    best_cv_roc = -1.0
    best_estimator: Any = None
    best_params: dict[str, Any] = {}

    for name, (pipe, param_grid) in candidates.items():
        logger.info("Tuning & benchmarking candidate: %s", name)
        search = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train)

        # Evaluate tuned estimator cleanly across CV splits for ROC-AUC & PR-AUC
        cv_scores = cross_validate(
            search.best_estimator_,
            X_train,
            y_train,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
            n_jobs=1,
        )
        roc_mean = float(np.mean(cv_scores["test_roc_auc"]))
        roc_std = float(np.std(cv_scores["test_roc_auc"]))
        pr_mean = float(np.mean(cv_scores["test_pr_auc"]))
        pr_std = float(np.std(cv_scores["test_pr_auc"]))

        row = {
            "model_name": name,
            "cv_roc_auc_mean": round(roc_mean, 4),
            "cv_roc_auc_std": round(roc_std, 4),
            "cv_pr_auc_mean": round(pr_mean, 4),
            "cv_pr_auc_std": round(pr_std, 4),
            "best_params": search.best_params_,
        }
        benchmark_rows.append(row)
        logger.info(
            "%s -> CV ROC-AUC: %.4f ± %.4f | CV PR-AUC: %.4f ± %.4f",
            name,
            roc_mean,
            roc_std,
            pr_mean,
            pr_std,
        )

        if roc_mean > best_cv_roc:
            best_cv_roc = roc_mean
            best_model_name = name
            best_estimator = search.best_estimator_
            best_params = search.best_params_

    if best_estimator is None:
        raise RuntimeError("No candidate estimator succeeded during cross-validation.")

    # Out-of-fold probability predictions for honest threshold optimization (zero test leakage)
    oof_proba = cross_val_predict(
        best_estimator,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    optimal_threshold = optimize_decision_threshold(
        y_train,
        oof_proba,
        metric=cfg.training.optimize_threshold_metric,
        min_precision_floor=cfg.training.min_precision_floor,
    )

    # Single honest evaluation on the held-out test set
    y_test_proba = best_estimator.predict_proba(X_test)[:, 1]
    test_metrics_default = compute_classification_metrics(y_test, y_test_proba, threshold=0.50)
    test_metrics_tuned = compute_classification_metrics(
        y_test, y_test_proba, threshold=optimal_threshold
    )

    logger.info(
        "Selected model: %s | Test ROC-AUC: %.4f | Test PR-AUC: %.4f | Tuned Threshold: %.4f (F1=%.4f, Recall=%.4f, Precision=%.4f)",
        best_model_name,
        test_metrics_tuned["roc_auc"],
        test_metrics_tuned["pr_auc"],
        optimal_threshold,
        test_metrics_tuned["f1"],
        test_metrics_tuned["recall"],
        test_metrics_tuned["precision"],
    )

    model_dir = cfg.resolve_path(cfg.artifacts.model_dir)
    reports_dir = cfg.resolve_path(cfg.artifacts.reports_dir)
    docs_assets_dir = cfg.resolve_path(cfg.artifacts.docs_assets_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    docs_assets_dir.mkdir(parents=True, exist_ok=True)

    # Save compact training sample for LinearExplainer fallback if linear model wins
    bg_sample = X_train.sample(n=min(200, len(X_train)), random_state=cfg.training.random_state)

    metadata: dict[str, Any] = {
        "version": __version__,
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "selected_model": best_model_name,
        "best_params": best_params,
        "dataset": {
            "total_rows": int(len(X)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "raw_feature_count": len(RAW_FEATURE_COLUMNS),
            "attrition_rate": round(float(y.mean()), 4),
        },
        "operating_threshold": optimal_threshold,
        "risk_thresholds": cfg.training.risk_thresholds.model_dump(),
        "cv_benchmark": benchmark_rows,
        "test_metrics_at_operating_threshold": test_metrics_tuned,
        "test_metrics_at_default_0_50": test_metrics_default,
    }

    bundle = {
        "pipeline": best_estimator,
        "background_X": bg_sample,
        "raw_features": list(RAW_FEATURE_COLUMNS),
        "feature_defaults": _compute_feature_defaults(X_train),
        "operating_threshold": optimal_threshold,
        "risk_thresholds": cfg.training.risk_thresholds.model_dump(),
        "metadata": metadata,
    }

    model_path = model_dir / cfg.artifacts.model_filename
    metadata_path = model_dir / cfg.artifacts.metadata_filename
    metrics_path = reports_dir / cfg.artifacts.metrics_filename

    joblib.dump(bundle, model_path)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    metrics_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if generate_charts:
        chart_dirs = [reports_dir, docs_assets_dir]
        generate_eda_charts(X, y, chart_dirs)
        generate_model_comparison_chart(benchmark_rows, chart_dirs)
        generate_evaluation_charts(
            y_test,
            y_test_proba,
            threshold=optimal_threshold,
            model_label=best_model_name,
            output_dirs=chart_dirs,
        )
        explainer = AttritionExplainer(best_estimator, background_X=bg_sample)
        explainer.generate_global_shap_charts(X_test, y_test_proba, chart_dirs)

    return metadata
