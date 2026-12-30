"""Evaluation metrics, threshold optimization, and publication-grade visual reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute binary classification metrics at a given probability threshold."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_proba_arr = np.asarray(y_proba, dtype=float)
    y_pred = (y_proba_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true_arr, y_proba_arr)), 4),
        "pr_auc": round(float(average_precision_score(y_true_arr, y_proba_arr)), 4),
        "brier_score": round(float(brier_score_loss(y_true_arr, y_proba_arr)), 4),
        "log_loss": round(float(log_loss(y_true_arr, y_proba_arr)), 4),
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true_arr, y_pred)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 4),
        "f2": round(float(fbeta_score(y_true_arr, y_pred, beta=2.0, zero_division=0)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def optimize_decision_threshold(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    metric: str = "f2",
    min_precision_floor: float = 0.35,
) -> float:
    """Find optimal out-of-fold probability threshold for minority-class retention targeting."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_proba_arr = np.asarray(y_proba, dtype=float)
    precisions, recalls, thresholds = precision_recall_curve(y_true_arr, y_proba_arr)

    if len(thresholds) == 0:
        return 0.50

    best_threshold = 0.50
    best_score = -1.0

    for idx, thresh in enumerate(thresholds):
        p = precisions[idx]
        r = recalls[idx]
        if p < min_precision_floor or (p + r) == 0:
            continue

        if metric.lower() == "f1":
            score = 2.0 * p * r / (p + r)
        else:
            beta_sq = 4.0  # F2 prioritizes catching at-risk leavers (recall)
            score = (1.0 + beta_sq) * p * r / (beta_sq * p + r)

        if score > best_score:
            best_score = score
            best_threshold = float(thresh)

    return round(float(np.clip(best_threshold, 0.15, 0.85)), 4)


def generate_eda_charts(
    X: pd.DataFrame,
    y: pd.Series,
    output_dirs: list[Path],
) -> None:
    """Generate clean, accurately labeled EDA charts from the dataset."""
    sns.set_theme(style="whitegrid")
    df = X.copy()
    df["Attrition"] = y.values

    # 1. 2x2 EDA overview dashboard
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    overtime_rate = df.groupby("OverTime")["Attrition"].mean().reindex(["No", "Yes"]) * 100
    bars_ot = axes[0, 0].bar(
        overtime_rate.index.astype(str),
        overtime_rate.values,
        color=["#2B6CB0", "#E53E3E"],
        width=0.55,
    )
    axes[0, 0].set_title("Attrition Rate by Overtime", fontsize=13, fontweight="bold")
    axes[0, 0].set_ylabel("Attrition Rate (%)")
    axes[0, 0].set_ylim(0, max(overtime_rate.values) * 1.22)
    for bar, val in zip(bars_ot, overtime_rate.values, strict=True):
        axes[0, 0].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    axes[0, 1].hist(
        [df[df["Attrition"] == 0]["Age"], df[df["Attrition"] == 1]["Age"]],
        bins=18,
        label=["Stayed", "Left"],
        color=["#2B6CB0", "#E53E3E"],
        alpha=0.75,
    )
    axes[0, 1].set_title("Age Distribution by Attrition", fontsize=13, fontweight="bold")
    axes[0, 1].set_xlabel("Age (Years)")
    axes[0, 1].set_ylabel("Employee Count")
    axes[0, 1].legend()

    sat_rate = df.groupby("JobSatisfaction")["Attrition"].mean().sort_index() * 100
    sat_labels = [f"Level {idx}" for idx in sat_rate.index]
    bars_sat = axes[1, 0].bar(
        sat_labels,
        sat_rate.values,
        color=["#E53E3E", "#DD6B20", "#38A169", "#2F855A"][: len(sat_rate)],
        width=0.58,
    )
    axes[1, 0].set_title("Attrition Rate by Job Satisfaction", fontsize=13, fontweight="bold")
    axes[1, 0].set_xlabel("Job Satisfaction (1 = Low, 4 = High)")
    axes[1, 0].set_ylabel("Attrition Rate (%)")
    axes[1, 0].set_ylim(0, max(sat_rate.values) * 1.22)
    for bar, val in zip(bars_sat, sat_rate.values, strict=True):
        axes[1, 0].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.6,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    axes[1, 1].boxplot(
        [df[df["Attrition"] == 0]["MonthlyIncome"], df[df["Attrition"] == 1]["MonthlyIncome"]],
        tick_labels=["Stayed", "Left"],
        patch_artist=True,
        boxprops={"facecolor": "#BEE3F8", "color": "#2B6CB0"},
        medianprops={"color": "#E53E3E", "linewidth": 2},
    )
    axes[1, 1].set_title("Monthly Income Distribution by Attrition", fontsize=13, fontweight="bold")
    axes[1, 1].set_ylabel("Monthly Income ($)")

    plt.tight_layout()
    for d in output_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "eda_overview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Tenure attrition plot
    fig_ten, ax_ten = plt.subplots(figsize=(12, 5))
    years_rate = df.groupby("YearsAtCompany")["Attrition"].mean().sort_index() * 100
    avg_rate = float(df["Attrition"].mean() * 100)
    ax_ten.bar(years_rate.index, years_rate.values, color="#2B6CB0", alpha=0.85)
    ax_ten.axhline(
        y=avg_rate,
        color="#E53E3E",
        linestyle="--",
        linewidth=1.8,
        label=f"Overall Average: {avg_rate:.1f}%",
    )
    ax_ten.set_title("Attrition Rate by Years at Company", fontsize=13, fontweight="bold")
    ax_ten.set_xlabel("Years at Company")
    ax_ten.set_ylabel("Attrition Rate (%)")
    ax_ten.legend()
    plt.tight_layout()
    for d in output_dirs:
        fig_ten.savefig(d / "tenure_attrition.png", dpi=150, bbox_inches="tight")
    plt.close(fig_ten)


def generate_model_comparison_chart(
    cv_results: list[dict[str, Any]],
    output_dirs: list[Path],
) -> None:
    """Plot cross-validated ROC-AUC and PR-AUC across benchmarked models."""
    sns.set_theme(style="whitegrid")
    df_res = pd.DataFrame(cv_results).sort_values("cv_roc_auc_mean", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    bars_roc = axes[0].barh(
        df_res["model_name"],
        df_res["cv_roc_auc_mean"],
        xerr=df_res["cv_roc_auc_std"],
        color="#2B6CB0",
        alpha=0.88,
        capsize=4,
    )
    axes[0].set_xlim(0.5, 1.0)
    axes[0].set_title("5-Fold Stratified CV: ROC-AUC", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Mean ROC-AUC (± std)")
    for bar, val in zip(bars_roc, df_res["cv_roc_auc_mean"], strict=True):
        axes[0].text(val + 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center")

    bars_pr = axes[1].barh(
        df_res["model_name"],
        df_res["cv_pr_auc_mean"],
        xerr=df_res["cv_pr_auc_std"],
        color="#2F855A",
        alpha=0.88,
        capsize=4,
    )
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_title("5-Fold Stratified CV: PR-AUC", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Mean PR-AUC (± std)")
    for bar, val in zip(bars_pr, df_res["cv_pr_auc_mean"], strict=True):
        axes[1].text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center")

    plt.tight_layout()
    for d in output_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_evaluation_charts(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    threshold: float,
    model_label: str,
    output_dirs: list[Path],
) -> None:
    """Plot confusion matrix, ROC curve, and Precision-Recall curve on held-out test set."""
    sns.set_theme(style="whitegrid")
    y_true_arr = np.asarray(y_true, dtype=int)
    y_proba_arr = np.asarray(y_proba, dtype=float)
    y_pred = (y_proba_arr >= threshold).astype(int)

    roc_auc = roc_auc_score(y_true_arr, y_proba_arr)
    pr_auc = average_precision_score(y_true_arr, y_proba_arr)
    baseline_prevalence = float(y_true_arr.mean())

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Stayed", "Left"],
        yticklabels=["Stayed", "Left"],
        ax=axes[0],
        annot_kws={"size": 13, "weight": "bold"},
    )
    axes[0].set_title(f"Confusion Matrix (t={threshold:.2f})", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")

    RocCurveDisplay.from_predictions(
        y_true_arr,
        y_proba_arr,
        ax=axes[1],
        name=f"{model_label} (AUC = {roc_auc:.3f})",
        plot_chance_level=True,
        color="#2B6CB0",
    )
    axes[1].set_title("Held-Out Test ROC Curve", fontsize=12, fontweight="bold")
    axes[1].legend(loc="lower right")

    PrecisionRecallDisplay.from_predictions(
        y_true_arr,
        y_proba_arr,
        ax=axes[2],
        name=f"{model_label} (AP = {pr_auc:.3f})",
        color="#2F855A",
    )
    axes[2].axhline(
        y=baseline_prevalence,
        color="gray",
        linestyle="--",
        label=f"Baseline Prevalence ({baseline_prevalence:.3f})",
    )
    axes[2].set_title("Held-Out Test Precision-Recall", fontsize=12, fontweight="bold")
    axes[2].legend(loc="upper right")

    plt.tight_layout()
    for d in output_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "model_evaluation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
