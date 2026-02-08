"""
Analysis and visualization module for FreshBrew.

This module provides utilities for analyzing evaluation results,
generating statistical reports, and creating visualizations for
the paper figures.

Key Features:
    - Result aggregation across models and JDK versions
    - Statistical comparison tests
    - Publication-quality figure generation
    - Markdown/LaTeX table export

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from freshbrew.analysis.figures import create_pass_rate_figure, create_cost_figure
from freshbrew.analysis.reports import generate_markdown_report, generate_latex_table
from freshbrew.analysis.statistics import run_statistical_tests

__all__ = [
    "create_cost_figure",
    "create_pass_rate_figure",
    "generate_latex_table",
    "generate_markdown_report",
    "run_statistical_tests",
]
