"""
Figure generation for FreshBrew.

This module creates publication-quality figures for the paper,
including pass rate bar charts, cost comparisons, and coverage
distribution plots.

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from freshbrew.evaluation.metrics import AggregateMetrics
from freshbrew.utils.logging_config import get_logger

logger = get_logger(__name__)

# Set publication style
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("colorblind")


def create_pass_rate_figure(
    metrics_by_model: dict[str, AggregateMetrics],
    output_path: str | Path | None = None,
    title: str = "Pass@1 Rate by Model",
    show_ci: bool = True,
    figsize: tuple[int, int] = (10, 6),
) -> plt.Figure:
    """Create bar chart of pass rates by model.

    Args:
        metrics_by_model: Dictionary mapping model names to metrics
        output_path: Path to save figure (optional)
        title: Figure title
        show_ci: Whether to show confidence intervals
        figsize: Figure size in inches

    Returns:
        Matplotlib Figure object
    """
    models = list(metrics_by_model.keys())
    pass_rates = [m.pass_rate * 100 for m in metrics_by_model.values()]

    fig, ax = plt.subplots(figsize=figsize)

    bars = ax.bar(models, pass_rates, color=sns.color_palette("colorblind", len(models)))

    # Add confidence intervals
    if show_ci:
        for i, (model, metrics) in enumerate(metrics_by_model.items()):
            ci_low, ci_high = metrics.confidence_interval
            ax.errorbar(
                i,
                pass_rates[i],
                yerr=[[pass_rates[i] - ci_low * 100], [ci_high * 100 - pass_rates[i]]],
                color="black",
                capsize=5,
                capthick=2,
            )

    # Add value labels on bars
    for bar, rate in zip(bars, pass_rates):
        height = bar.get_height()
        ax.annotate(
            f"{rate:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Pass@1 Rate (%)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylim(0, max(pass_rates) * 1.2 if pass_rates else 100)

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"Saved pass rate figure to {output_path}")

    return fig


def create_cost_figure(
    metrics_by_model: dict[str, AggregateMetrics],
    output_path: str | Path | None = None,
    title: str = "Cost per Successful Migration",
    figsize: tuple[int, int] = (10, 6),
) -> plt.Figure:
    """Create bar chart of cost per success by model.

    Args:
        metrics_by_model: Dictionary mapping model names to metrics
        output_path: Path to save figure
        title: Figure title
        figsize: Figure size

    Returns:
        Matplotlib Figure object
    """
    models = list(metrics_by_model.keys())
    costs = [m.cost_per_success for m in metrics_by_model.values()]

    # Handle infinite costs
    max_finite = max((c for c in costs if c != float("inf")), default=100)
    display_costs = [c if c != float("inf") else max_finite * 1.5 for c in costs]

    fig, ax = plt.subplots(figsize=figsize)

    colors = sns.color_palette("colorblind", len(models))
    bars = ax.bar(models, display_costs, color=colors)

    # Mark infinite costs
    for i, cost in enumerate(costs):
        if cost == float("inf"):
            bars[i].set_hatch("//")
            ax.annotate(
                "∞",
                xy=(i, display_costs[i]),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=14,
            )
        else:
            ax.annotate(
                f"${cost:.2f}",
                xy=(bars[i].get_x() + bars[i].get_width() / 2, display_costs[i]),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10,
            )

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Cost per Success ($)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"Saved cost figure to {output_path}")

    return fig


def create_coverage_distribution(
    coverage_deltas: list[float],
    output_path: str | Path | None = None,
    title: str = "Coverage Delta Distribution",
    threshold: float = 5.0,
    figsize: tuple[int, int] = (10, 6),
) -> plt.Figure:
    """Create histogram of coverage deltas.

    Args:
        coverage_deltas: List of coverage delta values
        output_path: Path to save figure
        title: Figure title
        threshold: Threshold line to draw
        figsize: Figure size

    Returns:
        Matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)

    ax.hist(
        coverage_deltas,
        bins=30,
        edgecolor="black",
        alpha=0.7,
        color=sns.color_palette("colorblind")[0],
    )

    # Add threshold line
    ax.axvline(
        x=threshold,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Threshold ({threshold}pp)",
    )

    ax.set_xlabel("Coverage Delta (percentage points)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend()

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"Saved coverage distribution to {output_path}")

    return fig


def create_model_comparison_heatmap(
    comparison_matrix: dict[str, dict[str, float]],
    output_path: str | Path | None = None,
    title: str = "Model Comparison (Pass Rate Difference)",
    figsize: tuple[int, int] = (10, 8),
) -> plt.Figure:
    """Create heatmap of pairwise model comparisons.

    Args:
        comparison_matrix: Nested dict with pass rate differences
        output_path: Path to save figure
        title: Figure title
        figsize: Figure size

    Returns:
        Matplotlib Figure object
    """
    models = list(comparison_matrix.keys())
    matrix = np.zeros((len(models), len(models)))

    for i, model_a in enumerate(models):
        for j, model_b in enumerate(models):
            if model_a in comparison_matrix and model_b in comparison_matrix[model_a]:
                matrix[i, j] = comparison_matrix[model_a][model_b]

    fig, ax = plt.subplots(figsize=figsize)

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".1f",
        cmap="RdYlGn",
        center=0,
        xticklabels=models,
        yticklabels=models,
        ax=ax,
    )

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Model B", fontsize=12)
    ax.set_ylabel("Model A", fontsize=12)

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"Saved comparison heatmap to {output_path}")

    return fig


__all__ = [
    "create_cost_figure",
    "create_coverage_distribution",
    "create_model_comparison_heatmap",
    "create_pass_rate_figure",
]
