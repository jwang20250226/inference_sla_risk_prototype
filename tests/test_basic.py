"""Basic tests for the SLA risk prototype."""

from __future__ import annotations

from sklearn.model_selection import train_test_split

from src.baseline import build_baseline_model
from src.data_generator import generate_synthetic_inference_data
from src.model import build_improved_model
from src.preprocessing import split_features_target


def test_data_generator_shape_and_columns():
    df = generate_synthetic_inference_data(n_samples=100, random_state=7)
    assert len(df) == 100
    assert "sla_breach" in df.columns
    assert "estimated_latency_ms" in df.columns
    assert set(df["sla_breach"].unique()).issubset({0, 1})


def test_feature_target_split():
    df = generate_synthetic_inference_data(n_samples=50, random_state=7)
    x, y = split_features_target(df)
    assert len(x) == 50
    assert len(y) == 50
    assert "sla_breach" not in x.columns
    assert "estimated_latency_ms" not in x.columns


def test_models_fit_and_predict():
    df = generate_synthetic_inference_data(n_samples=200, random_state=7)
    x, y = split_features_target(df)

    x_train, x_test, y_train, _ = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=7,
        stratify=y,
    )

    baseline = build_baseline_model(random_state=7)
    improved = build_improved_model(random_state=7)

    baseline.fit(x_train, y_train)
    improved.fit(x_train, y_train)

    assert len(baseline.predict(x_test)) == len(x_test)
    assert len(improved.predict(x_test)) == len(x_test)
