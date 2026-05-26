"""Run the reproducible SLA breach prediction experiment.

Usage:
    python experiments/run_experiment.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from sklearn.model_selection import train_test_split

# Make the repository root importable when running this script directly.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.baseline import build_baseline_model
from src.data_generator import generate_synthetic_inference_data
from src.evaluation import evaluate_classifier
from src.model import build_improved_model
from src.preprocessing import split_features_target
from src.visualization import (
    plot_latency_distribution,
    plot_metric_comparison,
    plot_roc_curves,
)


def main() -> None:
    """Generate data, train models, evaluate, and save artifacts."""
    output_dir = REPO_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    df = generate_synthetic_inference_data(n_samples=3000, random_state=42)
    print(f"Generated dataset shape: {df.shape}")

    dataset_path = output_dir / "synthetic_inference_telemetry.csv"
    df.to_csv(dataset_path, index=False)

    x, y = split_features_target(df)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    models = {
        "baseline_logistic_regression": build_baseline_model(random_state=42),
        "improved_random_forest": build_improved_model(random_state=42),
    }

    metrics = {}
    fitted_models = {}

    for model_name, model in models.items():
        model.fit(x_train, y_train)
        fitted_models[model_name] = model
        metrics[model_name] = evaluate_classifier(model, x_test, y_test)

    print("\nModel comparison:")
    for model_name, model_metrics in metrics.items():
        print(model_name)
        for metric_name, metric_value in model_metrics.items():
            if isinstance(metric_value, float):
                print(f"  {metric_name}: {metric_value:.4f}")
            else:
                print(f"  {metric_name}: {metric_value}")

    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plot_metric_comparison(metrics, output_dir / "metric_comparison.png")
    plot_latency_distribution(df, output_dir / "latency_distribution.png")
    plot_roc_curves(fitted_models, x_test, y_test, output_dir / "roc_curves.png")

    print(f"\nSaved dataset to {dataset_path}")
    print(f"Saved metrics to {metrics_path}")
    print(f"Saved plots to {output_dir}/")


if __name__ == "__main__":
    main()
