"""Visualization utilities for experiment outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import RocCurveDisplay


def plot_metric_comparison(metrics: Dict[str, Dict[str, float]], output_path: str | Path) -> None:
    """Plot selected evaluation metrics for baseline and improved model."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    selected = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
    rows = []
    for model_name, model_metrics in metrics.items():
        for metric in selected:
            rows.append(
                {
                    "model": model_name,
                    "metric": metric,
                    "value": model_metrics[metric],
                }
            )

    df = pd.DataFrame(rows)
    pivot = df.pivot(index="metric", columns="model", values="value")

    ax = pivot.plot(kind="bar", figsize=(9, 5))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("SLA Breach Prediction: Model Comparison")
    ax.legend(title="Model", loc="lower right")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_latency_distribution(df: pd.DataFrame, output_path: str | Path) -> None:
    """Plot synthetic latency distribution by SLA breach label."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ax = df.hist(column="estimated_latency_ms", by="sla_breach", bins=35, figsize=(9, 4))
    for axis in ax.flatten():
        axis.set_xlabel("Estimated latency (ms)")
        axis.set_ylabel("Count")
    plt.suptitle("Synthetic Latency Distribution by SLA Breach Label")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_roc_curves(models: Dict[str, object], x_test, y_test, output_path: str | Path) -> None:
    """Plot ROC curves for all fitted models."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    for model_name, model in models.items():
        RocCurveDisplay.from_estimator(model, x_test, y_test, name=model_name, ax=ax)

    ax.set_title("ROC Curves for SLA Breach Prediction")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
