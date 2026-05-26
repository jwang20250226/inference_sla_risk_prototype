# Limitations

This repository is a research prototype, not a production monitoring or alerting system.

## Synthetic data

The dataset is generated from a simplified synthetic rule. It does not represent real system telemetry, real customers, or a specific company environment. Results should be interpreted as a demonstration of methodology and software structure rather than evidence of real-world predictive performance.

## Simplified feature space

The prototype uses request-level tabular features. It does not model full orchestration graphs, pod-level metrics, network-level behavior, autoscaling events, cold starts, or time-series dependencies.

## No deployment component

The project does not include a serving endpoint, streaming pipeline, Kubernetes deployment, or dashboard. These are intentionally excluded to keep the prototype small and laptop-runnable.

## Limited model comparison

Only two lightweight models are included: logistic regression and random forest. This keeps the project easy to understand, but it does not exhaustively compare all possible approaches.

## No causal claims

The model can identify associations in the synthetic dataset, but it does not establish causal relationships between features and latency outcomes.

## Future validation required

A real applied research version would require anonymized production telemetry, stronger validation, model calibration, drift monitoring, and careful review by infrastructure and platform owners.
