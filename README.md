# Inference SLA Risk Prototype

## Project overview

This repository is a small research prototype for predicting whether an ML inference request pipeline is likely to breach a latency service-level objective (SLA). It is designed for a machine learning engineering background involving model serving, inference orchestration, Kubernetes-native ML platforms, REST/gRPC services, and low-latency model execution.

The project uses synthetic serving telemetry that mimics common signals in production inference systems, such as request size, pipeline depth, runtime type, serving mode, queue depth, CPU utilization, memory utilization, dependency calls, and model complexity.

## Research problem

**Narrow research problem:** Predict whether an individual ML inference pipeline execution will exceed a latency SLA threshold using lightweight tabular telemetry.

The prototype compares:

1. A simple baseline model using logistic regression.
2. An improved model using random forest classification.

The goal is not to build a production monitoring system. The goal is to show how a focused research question in ML infrastructure can be translated into a reproducible technical implementation.

## Why the topic matters

In model-serving platforms, inference latency can be affected by orchestration overhead, queueing, runtime choice, deployment mode, and pipeline complexity. Early estimation of SLA breach risk can help researchers and engineers study which operational factors are associated with unreliable inference performance.

This prototype keeps the scope intentionally narrow: it predicts a binary SLA breach label from synthetic request-level telemetry. It does not claim to represent any specific company system or production environment.

## Repository structure

```text
inference_sla_risk_prototype/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

Clone or download the repository, then create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick start

Run the full reproducible experiment:

```bash
python experiments/run_experiment.py
```

This will:

1. Generate synthetic ML serving telemetry.
2. Preprocess numeric and categorical features.
3. Train a logistic regression baseline.
4. Train a random forest improved model.
5. Evaluate both models.
6. Save metrics and visualizations to the `outputs/` folder.

## Methodology summary

The synthetic dataset represents request-level inference pipeline executions. Each row describes one execution, including workload, orchestration, serving, and resource indicators.

The label is `sla_breach`, where:

- `1` means estimated end-to-end latency is above the SLA threshold.
- `0` means estimated latency is within the SLA threshold.

The baseline model uses logistic regression because it is simple, fast, and interpretable. The improved model uses random forest classification because it can capture nonlinear relationships between telemetry signals and SLA breach risk.

Evaluation metrics include accuracy, precision, recall, F1 score, ROC-AUC, and average precision.

## Example output

After running:

```bash
python experiments/run_experiment.py
```

you should see output similar to:

```text
Generated dataset shape: (3000, 13)

Model comparison:
baseline_logistic_regression
  accuracy: 0.86
  precision: 0.78
  recall: 0.71
  f1: 0.74
  roc_auc: 0.91

improved_random_forest
  accuracy: 0.90
  precision: 0.83
  recall: 0.80
  f1: 0.81
  roc_auc: 0.95

Saved metrics to outputs/metrics.json
Saved plots to outputs/
```

Exact numbers may differ slightly depending on library versions.

## Limitations

This is a research prototype using synthetic data. It is useful for demonstrating a reproducible modeling workflow, but it is not validated against real production telemetry. It should not be used for operational decision-making without real data validation, monitoring, and domain-specific review.

See `docs/limitations.md` for details.

## Future work

Future work could include:

- Calibrated probability estimates for SLA risk.
- Time-window features from streaming telemetry.
- More explicit modeling of orchestration graph structure.
- Cost-latency trade-off analysis.
- Validation with anonymized real serving telemetry.
- Integration with a dashboard or alert simulation.

## Disclaimer

This repository is a research prototype. It is intentionally small, synthetic, and laptop-runnable. It does not represent a production system, does not use private company data, and does not claim real-world deployment impact.
