"""Preprocessing utilities for SLA breach prediction."""

from __future__ import annotations

from typing import List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "sla_breach"
LATENCY_COLUMN = "estimated_latency_ms"

CATEGORICAL_FEATURES: List[str] = [
    "runtime_type",
    "serving_mode",
    "protocol",
    "pipeline_pattern",
]

NUMERIC_FEATURES: List[str] = [
    "request_payload_kb",
    "model_complexity_score",
    "pipeline_steps",
    "dependency_calls",
    "queue_depth",
    "cpu_utilization",
    "memory_utilization",
    "recent_error_rate",
]


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split raw dataframe into model features and target label."""
    required = set(CATEGORICAL_FEATURES + NUMERIC_FEATURES + [TARGET_COLUMN])
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    x = df[CATEGORICAL_FEATURES + NUMERIC_FEATURES].copy()
    y = df[TARGET_COLUMN].copy()
    return x, y


def build_preprocessor() -> ColumnTransformer:
    """Build a scikit-learn column transformer for tabular telemetry."""
    return ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
