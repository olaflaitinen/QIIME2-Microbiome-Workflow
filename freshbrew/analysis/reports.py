"""
Report generation for FreshBrew.

This module generates markdown and LaTeX reports from evaluation
results for use in documentation and academic papers.

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from freshbrew.evaluation.metrics import AggregateMetrics
from freshbrew.utils.logging_config import get_logger

logger = get_logger(__name__)


def generate_markdown_report(
    metrics_by_model: dict[str, AggregateMetrics],
    title: str = "FreshBrew Evaluation Results",
    output_path: str | Path | None = None,
) -> str:
    """Generate markdown report from evaluation metrics.

    Args:
        metrics_by_model: Metrics keyed by model name
        title: Report title
        output_path: Optional path to write report

    Returns:
        Markdown string
    """
    lines = [
        f"# {title}",
        "",
        "## Summary",
        "",
        "| Model | Pass@1 (%) | PassGate (%) | Median Cost | Cost/Success |",
        "|-------|------------|--------------|-------------|--------------|",
    ]

    for model, metrics in sorted(metrics_by_model.items()):
        cost_per_success = (
            f"${metrics.cost_per_success:.2f}"
            if metrics.cost_per_success != float("inf")
            else "∞"
        )
        lines.append(
            f"| {model} | {metrics.pass_rate*100:.1f} | "
            f"{metrics.pass_gate_rate*100:.1f} | "
            f"${metrics.median_cost:.4f} | {cost_per_success} |"
        )

    lines.extend([
        "",
        "## Detailed Metrics",
        "",
    ])

    for model, metrics in sorted(metrics_by_model.items()):
        ci_low, ci_high = metrics.confidence_interval
        lines.extend([
            f"### {model}",
            "",
            f"- **Total Runs**: {metrics.total_runs}",
            f"- **Successful Runs**: {metrics.successful_runs}",
            f"- **Pass@1 Rate**: {metrics.pass_rate*100:.1f}% "
            f"(95% CI: [{ci_low*100:.1f}%, {ci_high*100:.1f}%])",
            f"- **PassGate Rate**: {metrics.pass_gate_rate*100:.1f}%",
            f"- **Mean Coverage Delta**: {metrics.mean_coverage_delta:.2f}pp "
            f"(σ={metrics.std_coverage_delta:.2f})",
            f"- **Mean Steps**: {metrics.mean_steps:.1f}",
            f"- **Total Cost**: ${metrics.total_cost:.2f}",
            f"- **Mean Duration**: {metrics.mean_duration:.1f}s",
            "",
        ])

    content = "\n".join(lines)

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")
        logger.info(f"Saved markdown report to {output_path}")

    return content


def generate_latex_table(
    metrics_by_model: dict[str, AggregateMetrics],
    caption: str = "FreshBrew Evaluation Results",
    label: str = "tab:results",
    output_path: str | Path | None = None,
) -> str:
    """Generate LaTeX table from evaluation metrics.

    Args:
        metrics_by_model: Metrics keyed by model name
        caption: Table caption
        label: LaTeX label
        output_path: Optional path to write table

    Returns:
        LaTeX string
    """
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{" + caption + r"}",
        r"\label{" + label + r"}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Model & Pass@1 (\%) & PassGate (\%) & Median Cost & Cost/Success & Steps \\",
        r"\midrule",
    ]

    for model, metrics in sorted(metrics_by_model.items()):
        # Escape underscores in model names
        model_escaped = model.replace("_", r"\_")

        cost_per_success = (
            f"\\${metrics.cost_per_success:.2f}"
            if metrics.cost_per_success != float("inf")
            else "$\\infty$"
        )

        lines.append(
            f"{model_escaped} & {metrics.pass_rate*100:.1f} & "
            f"{metrics.pass_gate_rate*100:.1f} & "
            f"\\${metrics.median_cost:.4f} & {cost_per_success} & "
            f"{metrics.mean_steps:.0f} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    content = "\n".join(lines)

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")
        logger.info(f"Saved LaTeX table to {output_path}")

    return content


def generate_jsonl_export(
    results: list[dict[str, Any]],
    output_path: str | Path,
) -> None:
    """Export results to JSONL format.

    Args:
        results: List of result dictionaries
        output_path: Output file path
    """
    import json

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result))
            f.write("\n")

    logger.info(f"Exported {len(results)} results to {output_path}")


__all__ = [
    "generate_jsonl_export",
    "generate_latex_table",
    "generate_markdown_report",
]
