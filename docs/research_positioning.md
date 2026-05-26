# Research Positioning

## Relation to the person's field

This prototype is positioned at the intersection of machine learning engineering, inference infrastructure, and applied data science. It reflects a background in model-serving systems, orchestration of inference workflows, scalable backend services, Kubernetes-native ML platforms, and latency-sensitive AI infrastructure.

The project focuses on a narrow technical question: whether lightweight serving telemetry can predict SLA breach risk for individual inference pipeline executions.

## Practical relevance of the problem

Inference platforms must balance model complexity, orchestration flexibility, serving mode, and latency constraints. Even when models are accurate, the surrounding infrastructure determines whether predictions can be delivered reliably within operational latency targets.

A small SLA breach prediction workflow can support research into questions such as:

- Which telemetry signals are associated with unreliable inference latency?
- How much predictive signal is available from request-level features?
- Whether nonlinear models provide a meaningful improvement over simple baselines.
- How synthetic data can be used to prototype infrastructure-risk modeling before private telemetry is available.

The prototype does not claim to solve production reliability. Instead, it provides a reproducible structure for studying an infrastructure-focused ML reliability problem.

## Demonstration of technical implementation ability

The repository demonstrates the ability to translate an infrastructure-oriented research idea into a complete technical workflow:

1. Defining a narrow predictive task.
2. Designing a transparent synthetic data generator.
3. Building modular preprocessing code.
4. Implementing a baseline method.
5. Implementing an improved method.
6. Evaluating models using appropriate binary classification metrics.
7. Producing reproducible outputs and visualizations.
8. Documenting methodology, limitations, and research positioning.

This structure shows practical implementation skill without exaggerating the scope or claiming deployment impact.

## Scope control

The project deliberately avoids becoming a broad platform, monitoring product, or production alerting service. It is a small research prototype that can run on a laptop within a few minutes.
