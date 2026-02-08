"""
Statistical analysis for FreshBrew.

This module provides statistical tests and analysis utilities for
comparing model performance and validating results.

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from freshbrew.evaluation.metrics import AggregateMetrics, RunMetrics
from freshbrew.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class StatisticalTestResult:
    """Result of a statistical test.

    Attributes:
        test_name: Name of the statistical test
        statistic: Test statistic value
        p_value: P-value
        significant: Whether result is significant at alpha=0.05
        effect_size: Effect size measure (if applicable)
        interpretation: Human-readable interpretation
    """

    test_name: str
    statistic: float
    p_value: float
    significant: bool
    effect_size: float | None = None
    interpretation: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "test_name": self.test_name,
            "statistic": round(self.statistic, 4),
            "p_value": round(self.p_value, 6),
            "significant": self.significant,
            "effect_size": round(self.effect_size, 4) if self.effect_size else None,
            "interpretation": self.interpretation,
        }


def fisher_exact_test(
    successes_a: int,
    trials_a: int,
    successes_b: int,
    trials_b: int,
    alpha: float = 0.05,
) -> StatisticalTestResult:
    """Perform Fisher's exact test for two proportions.

    Args:
        successes_a: Successes in group A
        trials_a: Total trials in group A
        successes_b: Successes in group B
        trials_b: Total trials in group B
        alpha: Significance level

    Returns:
        StatisticalTestResult
    """
    table = [
        [successes_a, trials_a - successes_a],
        [successes_b, trials_b - successes_b],
    ]

    odds_ratio, p_value = stats.fisher_exact(table)

    rate_a = successes_a / trials_a if trials_a > 0 else 0
    rate_b = successes_b / trials_b if trials_b > 0 else 0
    diff = rate_a - rate_b

    significant = p_value < alpha

    interpretation = (
        f"Pass rate difference: {diff*100:.1f}pp. "
        f"{'Statistically significant' if significant else 'Not significant'} "
        f"(p={p_value:.4f})."
    )

    return StatisticalTestResult(
        test_name="Fisher's Exact Test",
        statistic=odds_ratio,
        p_value=p_value,
        significant=significant,
        effect_size=diff,
        interpretation=interpretation,
    )


def mann_whitney_test(
    values_a: list[float],
    values_b: list[float],
    alpha: float = 0.05,
) -> StatisticalTestResult:
    """Perform Mann-Whitney U test for two distributions.

    Args:
        values_a: Values from group A
        values_b: Values from group B
        alpha: Significance level

    Returns:
        StatisticalTestResult
    """
    statistic, p_value = stats.mannwhitneyu(
        values_a,
        values_b,
        alternative="two-sided",
    )

    # Calculate effect size (rank-biserial correlation)
    n1, n2 = len(values_a), len(values_b)
    effect_size = 1 - (2 * statistic) / (n1 * n2)

    significant = p_value < alpha

    interpretation = (
        f"Median A: {np.median(values_a):.2f}, Median B: {np.median(values_b):.2f}. "
        f"{'Statistically significant' if significant else 'Not significant'} "
        f"difference (p={p_value:.4f})."
    )

    return StatisticalTestResult(
        test_name="Mann-Whitney U Test",
        statistic=statistic,
        p_value=p_value,
        significant=significant,
        effect_size=effect_size,
        interpretation=interpretation,
    )


def bootstrap_ci(
    values: list[float],
    statistic_fn: str = "mean",
    n_bootstrap: int = 10000,
    ci_level: float = 0.95,
) -> tuple[float, float, float]:
    """Compute bootstrap confidence interval.

    Args:
        values: Sample values
        statistic_fn: Statistic to compute ("mean" or "median")
        n_bootstrap: Number of bootstrap samples
        ci_level: Confidence level

    Returns:
        Tuple of (estimate, lower_bound, upper_bound)
    """
    values_array = np.array(values)
    n = len(values_array)

    fn = np.mean if statistic_fn == "mean" else np.median
    estimate = fn(values_array)

    # Bootstrap
    bootstrap_stats = []
    rng = np.random.default_rng(42)
    for _ in range(n_bootstrap):
        sample = rng.choice(values_array, size=n, replace=True)
        bootstrap_stats.append(fn(sample))

    alpha = 1 - ci_level
    lower = np.percentile(bootstrap_stats, alpha / 2 * 100)
    upper = np.percentile(bootstrap_stats, (1 - alpha / 2) * 100)

    return float(estimate), float(lower), float(upper)


def run_statistical_tests(
    metrics_a: AggregateMetrics,
    metrics_b: AggregateMetrics,
    runs_a: list[RunMetrics] | None = None,
    runs_b: list[RunMetrics] | None = None,
) -> dict[str, StatisticalTestResult]:
    """Run comprehensive statistical comparison between two models.

    Args:
        metrics_a: Aggregate metrics for model A
        metrics_b: Aggregate metrics for model B
        runs_a: Individual runs for model A (for distribution tests)
        runs_b: Individual runs for model B (for distribution tests)

    Returns:
        Dictionary of test name to result
    """
    results: dict[str, StatisticalTestResult] = {}

    # Fisher's exact test for pass rate
    results["pass_rate"] = fisher_exact_test(
        successes_a=metrics_a.successful_runs,
        trials_a=metrics_a.total_runs,
        successes_b=metrics_b.successful_runs,
        trials_b=metrics_b.total_runs,
    )

    # Distribution tests if individual runs provided
    if runs_a and runs_b:
        # Cost comparison
        costs_a = [r.cost_usd for r in runs_a]
        costs_b = [r.cost_usd for r in runs_b]
        if costs_a and costs_b:
            results["cost"] = mann_whitney_test(costs_a, costs_b)

        # Steps comparison
        steps_a = [r.steps_taken for r in runs_a]
        steps_b = [r.steps_taken for r in runs_b]
        if steps_a and steps_b:
            results["steps"] = mann_whitney_test(steps_a, steps_b)

        # Coverage delta comparison
        deltas_a = [r.coverage_delta for r in runs_a]
        deltas_b = [r.coverage_delta for r in runs_b]
        if deltas_a and deltas_b:
            results["coverage_delta"] = mann_whitney_test(deltas_a, deltas_b)

    logger.info(
        f"Statistical comparison: {metrics_a.model} vs {metrics_b.model}",
        extra={
            "pass_rate_significant": results["pass_rate"].significant,
            "pass_rate_p": results["pass_rate"].p_value,
        },
    )

    return results


def compute_effect_sizes(
    results_by_model: dict[str, list[RunMetrics]],
) -> dict[str, dict[str, float]]:
    """Compute effect sizes between all model pairs.

    Args:
        results_by_model: Results keyed by model name

    Returns:
        Nested dict of effect sizes: model_a -> model_b -> effect_size
    """
    models = list(results_by_model.keys())
    effect_sizes: dict[str, dict[str, float]] = {}

    for model_a in models:
        effect_sizes[model_a] = {}
        for model_b in models:
            if model_a == model_b:
                effect_sizes[model_a][model_b] = 0.0
                continue

            runs_a = results_by_model[model_a]
            runs_b = results_by_model[model_b]

            # Compute pass rate difference
            rate_a = sum(1 for r in runs_a if r.success) / len(runs_a) if runs_a else 0
            rate_b = sum(1 for r in runs_b if r.success) / len(runs_b) if runs_b else 0
            effect_sizes[model_a][model_b] = (rate_a - rate_b) * 100

    return effect_sizes


__all__ = [
    "StatisticalTestResult",
    "bootstrap_ci",
    "compute_effect_sizes",
    "fisher_exact_test",
    "mann_whitney_test",
    "run_statistical_tests",
]
