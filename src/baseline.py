"""Baseline model for SLA breach prediction."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def build_baseline_model(random_state: int = 42) -> Pipeline:
    """Create a logistic regression baseline pipeline.

    Logistic regression is used as a transparent benchmark for the improved
    model. It is fast, lightweight, and appropriate for binary classification.
    """
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )
