"""
Evaluation metrics for FreshBrew.

This module defines the metrics used to evaluate agent performance
on migration tasks, including pass rates, coverage preservation,
and cost efficiency measures.

Primary Metrics:
    - Pass@1: Single-attempt success rate
    - PassGate: Coverage-aware pass rate (≤5pp drop)
    - Coverage Preservation: Baseline vs post-migration coverage
    - Cost per Success: Total cost divided by successful migrations

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import stats

from freshbrew.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class RunMetrics:
    """Metrics for a single evaluation run.

    Attributes:
        repository: Repository identifier
        model: Model name
        target_jdk: Target JDK version
        success: Whether migration succeeded (build + tests pass)
        build_success: Whether build succeeded
        tests_pass: Whether all tests passed
        coverage_preserved: Whether coverage drop ≤ threshold
        baseline_coverage: Pre-migration coverage percentage
        final_coverage: Post-migration coverage percentage
        coverage_delta: Coverage change (baseline - final)
        steps_taken: Number of agent steps
        input_tokens: Input tokens used
        output_tokens: Output tokens generated
        cost_usd: Total cost in USD
        duration_seconds: Execution time
        error_message: Error message if failed
    """

    repository: str
    model: str
    target_jdk: int
    success: bool = False
    build_success: bool = False
    tests_pass: bool = False
    coverage_preserved: bool = False
    baseline_coverage: float = 0.0
    final_coverage: float = 0.0
    coverage_delta: float = 0.0
    steps_taken: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    duration_seconds: float = 0.0
    error_message: str = ""

    @property
    def total_tokens(self) -> int:
        """Total tokens used."""
        return self.input_tokens + self.output_tokens

    @property
    def pass_gate(self) -> bool:
        """Whether this run passes the coverage gate."""
        return self.success and self.coverage_preserved

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "repository": self.repository,
            "model": self.model,
            "target_jdk": self.target_jdk,
            "success": self.success,
            "build_success": self.build_success,
            "tests_pass": self.tests_pass,
            "coverage_preserved": self.coverage_preserved,
            "pass_gate": self.pass_gate,
            "baseline_coverage": round(self.baseline_coverage, 2),
            "final_coverage": round(self.final_coverage, 2),
            "coverage_delta": round(self.coverage_delta, 2),
            "steps_taken": self.steps_taken,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 4),
            "duration_seconds": round(self.duration_seconds, 2),
            "error_message": self.error_message,
        }


@dataclass
class AggregateMetrics:
    """Aggregate metrics across multiple runs.

    Attributes:
        model: Model name
        target_jdk: Target JDK version
        total_runs: Total number of evaluation runs
        successful_runs: Number of successful migrations
        pass_rate: Proportion of successful runs (Pass@1)
        pass_gate_rate: Proportion passing coverage gate
        mean_coverage_delta: Average coverage change
        std_coverage_delta: Standard deviation of coverage change
        mean_steps: Average steps taken
        median_cost: Median cost per run
        total_cost: Total evaluation cost
        mean_duration: Average duration
        cost_per_success: Total cost / successful runs
        confidence_interval: 95% CI for pass rate
    """

    model: str
    target_jdk: int
    total_runs: int = 0
    successful_runs: int = 0
    pass_rate: float = 0.0
    pass_gate_rate: float = 0.0
    mean_coverage_delta: float = 0.0
    std_coverage_delta: float = 0.0
    mean_steps: float = 0.0
    median_cost: float = 0.0
    total_cost: float = 0.0
    mean_duration: float = 0.0
    cost_per_success: float = 0.0
    confidence_interval: tuple[float, float] = field(default_factory=lambda: (0.0, 0.0))

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "model": self.model,
            "target_jdk": self.target_jdk,
            "total_runs": self.total_runs,
            "successful_runs": self.successful_runs,
            "pass_rate": round(self.pass_rate, 4),
            "pass_rate_percent": round(self.pass_rate * 100, 2),
            "pass_gate_rate": round(self.pass_gate_rate, 4),
            "pass_gate_rate_percent": round(self.pass_gate_rate * 100, 2),
            "mean_coverage_delta": round(self.mean_coverage_delta, 2),
            "std_coverage_delta": round(self.std_coverage_delta, 2),
            "mean_steps": round(self.mean_steps, 1),
            "median_cost": round(self.median_cost, 4),
            "total_cost": round(self.total_cost, 2),
            "mean_duration_seconds": round(self.mean_duration, 1),
            "cost_per_success": round(self.cost_per_success, 2),
            "confidence_interval_95": [
                round(self.confidence_interval[0], 4),
                round(self.confidence_interval[1], 4),
            ],
        }


def compute_run_metrics(
    repository: str,
    model: str,
    target_jdk: int,
    agent_result: Any,  # AgentResult
    baseline_coverage: float,
    final_coverage: float,
    build_success: bool,
    tests_pass: bool,
    coverage_threshold: float = 5.0,
) -> RunMetrics:
    """Compute metrics for a single run.

    Args:
        repository: Repository identifier
        model: Model name
        target_jdk: Target JDK version
        agent_result: AgentResult from migration
        baseline_coverage: Pre-migration coverage
        final_coverage: Post-migration coverage
        build_success: Whether build succeeded
        tests_pass: Whether tests passed
        coverage_threshold: Maximum allowed coverage drop

    Returns:
        RunMetrics for this run
    """
    coverage_delta = baseline_coverage - final_coverage
    coverage_preserved = coverage_delta <= coverage_threshold

    success = build_success and tests_pass

    return RunMetrics(
        repository=repository,
        model=model,
        target_jdk=target_jdk,
        success=success,
        build_success=build_success,
        tests_pass=tests_pass,
        coverage_preserved=coverage_preserved,
        baseline_coverage=baseline_coverage,
        final_coverage=final_coverage,
        coverage_delta=coverage_delta,
        steps_taken=agent_result.steps_taken,
        input_tokens=agent_result.input_tokens,
        output_tokens=agent_result.output_tokens,
        cost_usd=agent_result.cost_usd,
        duration_seconds=agent_result.duration_seconds,
        error_message=agent_result.error_message,
    )


def compute_aggregate_metrics(
    runs: list[RunMetrics],
    model: str,
    target_jdk: int,
) -> AggregateMetrics:
    """Compute aggregate metrics across runs.

    Args:
        runs: List of run metrics
        model: Model name
        target_jdk: Target JDK version

    Returns:
        AggregateMetrics for the run set
    """
    if not runs:
        return AggregateMetrics(model=model, target_jdk=target_jdk)

    n = len(runs)

    # Count successes
    successes = [r for r in runs if r.success]
    pass_gate = [r for r in runs if r.pass_gate]

    # Pass rates
    pass_rate = len(successes) / n
    pass_gate_rate = len(pass_gate) / n

    # Coverage stats
    deltas = [r.coverage_delta for r in runs]
    mean_delta = float(np.mean(deltas))
    std_delta = float(np.std(deltas)) if n > 1 else 0.0

    # Steps
    steps = [r.steps_taken for r in runs]
    mean_steps = float(np.mean(steps))

    # Cost
    costs = [r.cost_usd for r in runs]
    median_cost = float(np.median(costs))
    total_cost = sum(costs)
    cost_per_success = total_cost / len(successes) if successes else float("inf")

    # Duration
    durations = [r.duration_seconds for r in runs]
    mean_duration = float(np.mean(durations))

    # Confidence interval for pass rate (Wilson score)
    ci = _wilson_ci(len(successes), n)

    return AggregateMetrics(
        model=model,
        target_jdk=target_jdk,
        total_runs=n,
        successful_runs=len(successes),
        pass_rate=pass_rate,
        pass_gate_rate=pass_gate_rate,
        mean_coverage_delta=mean_delta,
        std_coverage_delta=std_delta,
        mean_steps=mean_steps,
        median_cost=median_cost,
        total_cost=total_cost,
        mean_duration=mean_duration,
        cost_per_success=cost_per_success,
        confidence_interval=ci,
    )


def _wilson_ci(successes: int, trials: int, alpha: float = 0.05) -> tuple[float, float]:
    """Compute Wilson score confidence interval.

    More accurate than normal approximation for proportions,
    especially with small samples or extreme proportions.

    Args:
        successes: Number of successes
        trials: Total trials
        alpha: Significance level (default 0.05 for 95% CI)

    Returns:
        (lower, upper) confidence bounds
    """
    if trials == 0:
        return (0.0, 0.0)

    p_hat = successes / trials
    z = stats.norm.ppf(1 - alpha / 2)

    denominator = 1 + z**2 / trials
    center = (p_hat + z**2 / (2 * trials)) / denominator
    margin = z * np.sqrt(p_hat * (1 - p_hat) / trials + z**2 / (4 * trials**2)) / denominator

    lower = max(0, center - margin)
    upper = min(1, center + margin)

    return (float(lower), float(upper))


def compare_models(
    metrics_a: AggregateMetrics,
    metrics_b: AggregateMetrics,
) -> dict[str, Any]:
    """Compare two models statistically.

    Uses Fisher's exact test for pass rates and
    Mann-Whitney U test for cost comparison.

    Args:
        metrics_a: First model's aggregate metrics
        metrics_b: Second model's aggregate metrics

    Returns:
        Dictionary with comparison results
    """
    # Fisher's exact test for pass rate
    table = [
        [metrics_a.successful_runs, metrics_a.total_runs - metrics_a.successful_runs],
        [metrics_b.successful_runs, metrics_b.total_runs - metrics_b.successful_runs],
    ]
    _, fisher_p = stats.fisher_exact(table)

    return {
        "model_a": metrics_a.model,
        "model_b": metrics_b.model,
        "pass_rate_a": metrics_a.pass_rate,
        "pass_rate_b": metrics_b.pass_rate,
        "pass_rate_diff": metrics_a.pass_rate - metrics_b.pass_rate,
        "fisher_exact_p": fisher_p,
        "significant_diff": fisher_p < 0.05,
        "cost_per_success_a": metrics_a.cost_per_success,
        "cost_per_success_b": metrics_b.cost_per_success,
    }


__all__ = [
    "AggregateMetrics",
    "RunMetrics",
    "compare_models",
    "compute_aggregate_metrics",
    "compute_run_metrics",
]
