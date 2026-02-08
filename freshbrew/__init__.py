"""
FreshBrew: A Benchmark for Evaluating AI Agents on Java Code Migration.

This package provides a comprehensive benchmark system for evaluating AI agents
on Java code migration tasks from JDK 8 to JDK 17 and JDK 21. It implements the
complete methodology described in the research paper "FreshBrew: A Benchmark for
Evaluating AI Agents on Java Code Migration" by May et al. (2025).

Key Components:
    - dataset: Dataset curation pipeline for Java repository filtering
    - agent: CodeAct agent framework with multi-model support
    - evaluation: Three-gate evaluation protocol with reward hacking detection
    - baseline: OpenRewrite integration for deterministic baseline
    - analysis: Statistical analysis and visualization tools

Example:
    >>> import freshbrew
    >>> print(freshbrew.__version__)
    1.0.0

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from freshbrew.__version__ import (
    __author__,
    __author_email__,
    __license__,
    __title__,
    __version__,
)

__all__ = [
    "__title__",
    "__version__",
    "__author__",
    "__author_email__",
    "__license__",
]
