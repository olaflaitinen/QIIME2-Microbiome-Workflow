"""
Command-line interface for FreshBrew.

This module provides the CLI for running dataset curation, evaluation,
and analysis from the command line using Click.

Usage:
    freshbrew curate --output dataset.jsonl
    freshbrew evaluate --dataset dataset.jsonl --model gemini-2.5-flash
    freshbrew analyze --results results.json --output report.md

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import click
from rich.console import Console
from rich.progress import Progress
from rich.table import Table

from freshbrew import __version__
from freshbrew.config import FreshBrewConfig, load_config
from freshbrew.utils.logging_config import setup_logging

console = Console()


@click.group()
@click.version_option(__version__, "--version", "-V")
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose output")
@click.option("--config", "-c", type=click.Path(), help="Path to config file")
@click.pass_context
def cli(ctx: click.Context, verbose: bool, config: str | None) -> None:
    """FreshBrew - AI Agent Benchmark for Java Code Migration.

    This tool provides commands for dataset curation, evaluation,
    and analysis of AI agent performance on JDK migration tasks.
    """
    ctx.ensure_object(dict)

    # Setup logging
    log_level = "DEBUG" if verbose else "INFO"
    setup_logging(level=log_level)

    # Load config
    if config:
        ctx.obj["config"] = load_config(Path(config))
    else:
        ctx.obj["config"] = load_config()


@cli.command()
@click.option("--output", "-o", type=click.Path(), default="dataset.jsonl", help="Output file")
@click.option("--max-repos", "-n", type=int, help="Maximum repositories to curate")
@click.option("--min-stars", type=int, default=76, help="Minimum GitHub stars")
@click.pass_context
def curate(ctx: click.Context, output: str, max_repos: int | None, min_stars: int) -> None:
    """Curate dataset from GitHub repositories.

    Runs the seven-stage filtering pipeline to create a benchmark dataset
    of Java repositories suitable for JDK migration evaluation.
    """
    from freshbrew.dataset.curator import DatasetCurator

    console.print("[bold blue]FreshBrew Dataset Curation[/bold blue]")
    console.print(f"Output: {output}")
    console.print(f"Min stars: {min_stars}")

    config: FreshBrewConfig = ctx.obj["config"]
    config.dataset.min_stars = min_stars

    curator = DatasetCurator(config=config)

    entries = []
    with Progress() as progress:
        task = progress.add_task("[green]Curating...", total=max_repos or 100)

        for entry in curator.curate(max_repos=max_repos):
            entries.append(entry)
            progress.update(task, advance=1, description=f"[green]{entry.name}")

    curator.save_dataset(entries, output)

    # Show statistics
    stats = curator.get_statistics()
    table = Table(title="Curation Statistics")
    table.add_column("Stage")
    table.add_column("Count")

    for key, value in stats.items():
        table.add_row(key.replace("_", " ").title(), str(value))

    console.print(table)
    console.print(f"[bold green]✓ Curated {len(entries)} repositories[/bold green]")


@cli.command()
@click.option("--dataset", "-d", type=click.Path(exists=True), required=True, help="Dataset file")
@click.option("--model", "-m", type=str, required=True, help="Model name")
@click.option("--target-jdk", "-j", type=int, default=17, help="Target JDK version")
@click.option("--max-repos", "-n", type=int, help="Maximum repositories to evaluate")
@click.option("--output", "-o", type=click.Path(), default="results.json", help="Output file")
@click.pass_context
def evaluate(
    ctx: click.Context,
    dataset: str,
    model: str,
    target_jdk: int,
    max_repos: int | None,
    output: str,
) -> None:
    """Evaluate an agent on the benchmark dataset.

    Runs the specified model on repositories from the dataset and
    collects metrics including pass rate, coverage preservation, and cost.
    """
    from freshbrew.agent.codeact import CodeActAgent
    from freshbrew.config import get_model_config
    from freshbrew.dataset.curator import DatasetCurator
    from freshbrew.evaluation.evaluator import Evaluator

    console.print("[bold blue]FreshBrew Evaluation[/bold blue]")
    console.print(f"Dataset: {dataset}")
    console.print(f"Model: {model}")
    console.print(f"Target JDK: {target_jdk}")

    config: FreshBrewConfig = ctx.obj["config"]

    # Load dataset
    curator = DatasetCurator(config=config)
    entries = curator.load_dataset(dataset)
    console.print(f"Loaded {len(entries)} repositories")

    # Create agent
    try:
        model_config = get_model_config(model)
        agent = CodeActAgent(model_config=model_config)
    except KeyError:
        console.print(f"[red]Unknown model: {model}[/red]")
        console.print("Available models:", list(config.models.keys()))
        sys.exit(1)

    # Run evaluation
    evaluator = Evaluator(config=config)

    results = []
    with Progress() as progress:
        task = progress.add_task("[green]Evaluating...", total=max_repos or len(entries))

        for result in evaluator.evaluate_dataset(
            entries=entries,
            model=model,
            target_jdk=target_jdk,
            agent=agent,
            max_entries=max_repos,
        ):
            results.append(result)
            status = "✓" if result.metrics.success else "✗"
            progress.update(
                task,
                advance=1,
                description=f"[green]{result.repository.name} {status}",
            )

    # Save results
    evaluator.save_results(output)

    # Show summary
    metrics = evaluator.get_aggregate_metrics(model=model, target_jdk=target_jdk)
    if metrics:
        table = Table(title=f"Evaluation Summary: {model}")
        table.add_column("Metric")
        table.add_column("Value")

        table.add_row("Total Runs", str(metrics.total_runs))
        table.add_row("Successful", str(metrics.successful_runs))
        table.add_row("Pass@1 Rate", f"{metrics.pass_rate*100:.1f}%")
        table.add_row("PassGate Rate", f"{metrics.pass_gate_rate*100:.1f}%")
        table.add_row("Median Cost", f"${metrics.median_cost:.4f}")
        table.add_row("Total Cost", f"${metrics.total_cost:.2f}")

        console.print(table)

    console.print(f"[bold green]✓ Results saved to {output}[/bold green]")


@cli.command()
@click.option("--results", "-r", type=click.Path(exists=True), required=True, help="Results file")
@click.option("--output", "-o", type=click.Path(), default="report.md", help="Output report")
@click.option("--format", "-f", type=click.Choice(["markdown", "latex"]), default="markdown")
@click.option("--figures", type=click.Path(), help="Output directory for figures")
@click.pass_context
def analyze(
    ctx: click.Context,
    results: str,
    output: str,
    format: str,
    figures: str | None,
) -> None:
    """Analyze evaluation results and generate reports.

    Produces summary statistics, comparison tables, and figures
    from evaluation results.
    """
    from freshbrew.analysis.figures import create_cost_figure, create_pass_rate_figure
    from freshbrew.analysis.reports import generate_latex_table, generate_markdown_report
    from freshbrew.evaluation.metrics import AggregateMetrics, RunMetrics, compute_aggregate_metrics

    console.print("[bold blue]FreshBrew Analysis[/bold blue]")
    console.print(f"Results: {results}")

    # Load results
    with open(results, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Convert to metrics
    runs_by_model: dict[str, list[RunMetrics]] = {}
    for result in data.get("results", []):
        metrics_data = result.get("metrics", {})
        model = metrics_data.get("model", "unknown")
        run = RunMetrics(**metrics_data)

        if model not in runs_by_model:
            runs_by_model[model] = []
        runs_by_model[model].append(run)

    # Compute aggregates
    metrics_by_model: dict[str, AggregateMetrics] = {}
    for model, runs in runs_by_model.items():
        target_jdk = runs[0].target_jdk if runs else 0
        metrics_by_model[model] = compute_aggregate_metrics(runs, model, target_jdk)

    # Generate report
    if format == "markdown":
        report = generate_markdown_report(metrics_by_model, output_path=output)
    else:
        report = generate_latex_table(metrics_by_model, output_path=output)

    console.print(f"[bold green]✓ Report saved to {output}[/bold green]")

    # Generate figures
    if figures:
        figures_path = Path(figures)
        figures_path.mkdir(parents=True, exist_ok=True)

        create_pass_rate_figure(
            metrics_by_model,
            output_path=figures_path / "pass_rate.png",
        )
        create_cost_figure(
            metrics_by_model,
            output_path=figures_path / "cost.png",
        )

        console.print(f"[bold green]✓ Figures saved to {figures}[/bold green]")


@cli.command()
@click.pass_context
def models(ctx: click.Context) -> None:
    """List available models and their configurations."""
    config: FreshBrewConfig = ctx.obj["config"]

    table = Table(title="Available Models")
    table.add_column("Name")
    table.add_column("Provider")
    table.add_column("Input Price")
    table.add_column("Output Price")

    for name, model_config in config.models.items():
        table.add_row(
            name,
            model_config.provider,
            f"${model_config.input_price:.2f}/M",
            f"${model_config.output_price:.2f}/M",
        )

    console.print(table)


def main() -> None:
    """Main entry point."""
    cli(obj={})


if __name__ == "__main__":
    main()
