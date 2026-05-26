# Methodology

## Research question

Can lightweight request-level telemetry predict whether an ML inference pipeline execution will breach a latency SLA?

This question is intentionally narrow. The unit of analysis is one synthetic inference pipeline execution. The target variable is a binary SLA breach label.

## Data design

The project uses synthetic data because real inference telemetry is often private, system-specific, and difficult to share. The generator creates features inspired by common model-serving and orchestration settings:

- Runtime type: ONNX, TensorFlow, or Python.
- Serving mode: remote serving or embedded/in-process serving.
- Protocol: REST or gRPC.
- Pipeline pattern: single, sequential, parallel, or conditional execution.
- Request payload size.
- Model complexity score.
- Pipeline step count.
- Dependency call count.
- Queue depth.
- CPU and memory utilization.
- Recent error rate.

The synthetic latency value is created from a transparent rule combining these features with random noise. The binary label is created by comparing estimated latency with a configurable SLA threshold.

## Modeling approach

The experiment compares two methods.

### Baseline: logistic regression

Logistic regression provides a simple benchmark. It is lightweight, reproducible, and suitable for understanding whether a linear model can separate high-risk and low-risk executions.

### Improved method: random forest

Random forest is used as the improved method because SLA risk can be nonlinear. For example, queue depth may be manageable for simple single-model execution but risky for multi-step sequential pipelines. A tree-based model can capture these interactions without requiring deep learning.

## Preprocessing

Categorical features are one-hot encoded. Numeric features are standardized. Preprocessing is included inside scikit-learn pipelines to avoid train-test leakage.

## Evaluation

The experiment uses a stratified train-test split. The following metrics are reported:

- Accuracy.
- Precision.
- Recall.
- F1 score.
- ROC-AUC.
- Average precision.
- Confusion matrix counts.

Precision and recall are included because SLA breach prediction often involves an operational trade-off: too many false positives may create noisy alerts, while too many false negatives may miss risky executions.

## Reproducibility

The synthetic data generator and train-test split use fixed random seeds. Running `python experiments/run_experiment.py` should reproduce the same workflow and save outputs under `outputs/`.
