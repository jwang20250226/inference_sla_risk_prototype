"""Synthetic data generator for ML inference SLA breach prediction.

The generated data is not meant to reproduce any real production system.
It creates realistic-looking request-level telemetry for a model-serving
pipeline so that experiments can run without private data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_inference_data(
    n_samples: int = 3000,
    random_state: int = 42,
    sla_threshold_ms: float = 500.0,
) -> pd.DataFrame:
    """Generate synthetic request-level inference telemetry.

    Parameters
    ----------
    n_samples:
        Number of request executions to generate.
    random_state:
        Random seed for reproducibility.
    sla_threshold_ms:
        Latency threshold used to create the binary target.

    Returns
    -------
    pandas.DataFrame
        Dataset with feature columns, estimated latency, and SLA breach label.
    """
    rng = np.random.default_rng(random_state)

    runtime_type = rng.choice(
        ["onnx", "tensorflow", "python"],
        size=n_samples,
        p=[0.42, 0.36, 0.22],
    )
    serving_mode = rng.choice(
        ["remote", "embedded"],
        size=n_samples,
        p=[0.64, 0.36],
    )
    protocol = rng.choice(["rest", "grpc"], size=n_samples, p=[0.55, 0.45])
    pipeline_pattern = rng.choice(
        ["single", "sequential", "parallel", "conditional"],
        size=n_samples,
        p=[0.30, 0.36, 0.22, 0.12],
    )

    request_payload_kb = rng.lognormal(mean=3.2, sigma=0.7, size=n_samples)
    model_complexity_score = rng.gamma(shape=2.0, scale=1.4, size=n_samples)
    pipeline_steps = rng.integers(1, 7, size=n_samples)
    dependency_calls = rng.poisson(lam=1.4, size=n_samples)
    queue_depth = rng.poisson(lam=7.0, size=n_samples)
    cpu_utilization = rng.beta(3.0, 2.5, size=n_samples)
    memory_utilization = rng.beta(2.5, 3.0, size=n_samples)
    recent_error_rate = rng.beta(1.5, 18.0, size=n_samples)

    runtime_effect = np.select(
        [runtime_type == "onnx", runtime_type == "tensorflow", runtime_type == "python"],
        [-35.0, 5.0, 45.0],
    )
    serving_effect = np.where(serving_mode == "embedded", -55.0, 25.0)
    protocol_effect = np.where(protocol == "grpc", -18.0, 10.0)
    pattern_effect = np.select(
        [
            pipeline_pattern == "single",
            pipeline_pattern == "sequential",
            pipeline_pattern == "parallel",
            pipeline_pattern == "conditional",
        ],
        [-30.0, 45.0, 20.0, 35.0],
    )

    noise = rng.normal(0, 45, size=n_samples)

    latency_ms = (
        110.0
        + 1.9 * request_payload_kb
        + 28.0 * model_complexity_score
        + 34.0 * pipeline_steps
        + 22.0 * dependency_calls
        + 9.5 * queue_depth
        + 180.0 * cpu_utilization
        + 95.0 * memory_utilization
        + 420.0 * recent_error_rate
        + runtime_effect
        + serving_effect
        + protocol_effect
        + pattern_effect
        + noise
    )

    latency_ms = np.maximum(latency_ms, 20.0)
    sla_breach = (latency_ms > sla_threshold_ms).astype(int)

    data = pd.DataFrame(
        {
            "runtime_type": runtime_type,
            "serving_mode": serving_mode,
            "protocol": protocol,
            "pipeline_pattern": pipeline_pattern,
            "request_payload_kb": request_payload_kb,
            "model_complexity_score": model_complexity_score,
            "pipeline_steps": pipeline_steps,
            "dependency_calls": dependency_calls,
            "queue_depth": queue_depth,
            "cpu_utilization": cpu_utilization,
            "memory_utilization": memory_utilization,
            "recent_error_rate": recent_error_rate,
            "estimated_latency_ms": latency_ms,
            "sla_breach": sla_breach,
        }
    )

    return data


if __name__ == "__main__":
    df = generate_synthetic_inference_data()
    print(df.head())
    print(df["sla_breach"].value_counts(normalize=True).rename("class_share"))
