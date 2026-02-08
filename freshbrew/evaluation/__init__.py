"""
Evaluation module for FreshBrew.

This module provides the complete evaluation pipeline for assessing
agent performance on Java migration tasks. It implements the metrics
and evaluation protocol from the paper.

Key Components:
    - Evaluator: Main evaluation orchestrator
    - Metrics: Pass rate, coverage preservation, cost tracking
    - Analysis: Statistical analysis and reporting

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from freshbrew.evaluation.evaluator import EvaluationResult, Evaluator
from freshbrew.evaluation.metrics import (
    AggregateMetrics,
    RunMetrics,
    compute_aggregate_metrics,
    compute_run_metrics,
)

__all__ = [
    "AggregateMetrics",
    "EvaluationResult",
    "Evaluator",
    "RunMetrics",
    "compute_aggregate_metrics",
    "compute_run_metrics",
]
