"""Improved model for SLA breach prediction."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def build_improved_model(random_state: int = 42) -> Pipeline:
    """Create an improved random forest pipeline.

    Random forest can capture nonlinear interactions among queue depth,
    runtime type, serving mode, pipeline depth, and resource utilization.
    """
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=180,
                    max_depth=8,
                    min_samples_leaf=6,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
