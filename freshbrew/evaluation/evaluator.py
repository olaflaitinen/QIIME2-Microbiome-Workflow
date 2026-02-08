"""
Evaluation orchestrator for FreshBrew.

This module provides the main Evaluator class that orchestrates the
complete evaluation pipeline including agent execution, verification,
and metrics collection.

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import git

from freshbrew.agent.base import AgentResult, AgentStatus, BaseAgent
from freshbrew.agent.codeact import CodeActAgent
from freshbrew.config import FreshBrewConfig, load_config
from freshbrew.dataset.coverage import CoverageReport, JaCoCoParser
from freshbrew.dataset.curator import RepositoryEntry
from freshbrew.dataset.maven_utils import MavenBuildResult, MavenRunner
from freshbrew.evaluation.metrics import (
    AggregateMetrics,
    RunMetrics,
    compute_aggregate_metrics,
    compute_run_metrics,
)
from freshbrew.utils.db import get_database
from freshbrew.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class EvaluationResult:
    """Result of a single repository evaluation.

    Attributes:
        repository: Repository entry
        model: Model used
        target_jdk: Target JDK version
        agent_result: Agent execution result
        verification: Build/test verification results
        metrics: Computed metrics
        baseline_coverage: Pre-migration coverage
        final_coverage: Post-migration coverage
        timestamp: Evaluation timestamp
    """

    repository: RepositoryEntry
    model: str
    target_jdk: int
    agent_result: AgentResult
    verification: dict[str, Any]
    metrics: RunMetrics
    baseline_coverage: float = 0.0
    final_coverage: float = 0.0
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "repository": self.repository.to_dict(),
            "model": self.model,
            "target_jdk": self.target_jdk,
            "agent_result": self.agent_result.to_dict(),
            "verification": self.verification,
            "metrics": self.metrics.to_dict(),
            "baseline_coverage": self.baseline_coverage,
            "final_coverage": self.final_coverage,
            "timestamp": self.timestamp.isoformat(),
        }


class Evaluator:
    """Main evaluation orchestrator.

    Manages the complete evaluation workflow including:
    1. Repository checkout
    2. Baseline verification (JDK 8)
    3. Agent execution for migration
    4. Post-migration verification
    5. Coverage comparison
    6. Metrics computation

    Attributes:
        config: FreshBrew configuration
        agent: Migration agent
        maven: Maven runner
        jacoco: JaCoCo parser
    """

    def __init__(
        self,
        config: FreshBrewConfig | None = None,
        agent: BaseAgent | None = None,
        work_dir: Path | None = None,
    ) -> None:
        """Initialize evaluator.

        Args:
            config: FreshBrew configuration
            agent: Agent to use (creates CodeActAgent if None)
            work_dir: Working directory for evaluations
        """
        self.config = config or load_config()

        # Initialize components
        self.maven = MavenRunner(
            jdk8_path=self.config.evaluation.jdk8_path or None,
            jdk17_path=self.config.evaluation.jdk17_path or None,
            jdk21_path=self.config.evaluation.jdk21_path or None,
            timeout=self.config.evaluation.build_timeout,
        )
        self.jacoco = JaCoCoParser()

        # Agent will be set per-model
        self._agent = agent

        # Working directory
        self.work_dir = work_dir or Path(tempfile.mkdtemp(prefix="freshbrew_eval_"))
        self.work_dir.mkdir(parents=True, exist_ok=True)

        # Results storage
        self.results: list[EvaluationResult] = []

        logger.info(
            "Initialized Evaluator",
            extra={"work_dir": str(self.work_dir)},
        )

    def _clone_repository(
        self,
        entry: RepositoryEntry,
    ) -> Path | None:
        """Clone repository for evaluation.

        Args:
            entry: Repository entry

        Returns:
            Path to cloned repository or None
        """
        repo_path = self.work_dir / f"{entry.owner}_{entry.name}"

        if repo_path.exists():
            shutil.rmtree(repo_path)

        try:
            logger.debug(f"Cloning {entry.url}")
            repo = git.Repo.clone_from(entry.url, repo_path)

            # Checkout specific commit if available
            if entry.commit_sha:
                repo.git.checkout(entry.commit_sha)

            return repo_path

        except git.GitCommandError as e:
            logger.error(f"Failed to clone {entry.url}: {e}")
            return None

    def _verify_baseline(self, repo_path: Path) -> tuple[bool, float]:
        """Verify baseline JDK 8 build and get coverage.

        Args:
            repo_path: Path to repository

        Returns:
            Tuple of (success, coverage_percent)
        """
        logger.info("Verifying baseline (JDK 8)")

        # Run build with coverage
        result = self.maven.execute(
            repo_path,
            jdk_version=8,
            goals=["clean", "verify", "jacoco:report"],
            extra_options=["-Djacoco.skip=false"],
        )

        if not result.success or not result.tests_passed:
            logger.warning("Baseline verification failed")
            return False, 0.0

        # Parse coverage
        coverage_report = self.jacoco.parse_aggregate(repo_path)
        coverage = coverage_report.line_coverage_percent if coverage_report else 0.0

        logger.info(
            "Baseline verified",
            extra={"coverage": f"{coverage:.1f}%"},
        )

        return True, coverage

    def _verify_post_migration(
        self,
        repo_path: Path,
        target_jdk: int,
    ) -> tuple[bool, bool, float]:
        """Verify post-migration build and coverage.

        Args:
            repo_path: Path to repository
            target_jdk: Target JDK version

        Returns:
            Tuple of (build_success, tests_pass, coverage_percent)
        """
        logger.info(f"Verifying post-migration (JDK {target_jdk})")

        # Run build with coverage
        result = self.maven.execute(
            repo_path,
            jdk_version=target_jdk,
            goals=["clean", "verify", "jacoco:report"],
            extra_options=["-Djacoco.skip=false"],
        )

        build_success = result.success
        tests_pass = result.tests_passed

        # Parse coverage
        coverage_report = self.jacoco.parse_aggregate(repo_path)
        coverage = coverage_report.line_coverage_percent if coverage_report else 0.0

        logger.info(
            "Post-migration verification",
            extra={
                "build_success": build_success,
                "tests_pass": tests_pass,
                "coverage": f"{coverage:.1f}%",
            },
        )

        return build_success, tests_pass, coverage

    def evaluate_single(
        self,
        entry: RepositoryEntry,
        model: str,
        target_jdk: int,
        agent: BaseAgent | None = None,
    ) -> EvaluationResult | None:
        """Evaluate a single repository.

        Args:
            entry: Repository entry
            model: Model name
            target_jdk: Target JDK version
            agent: Agent to use (uses self._agent if None)

        Returns:
            EvaluationResult or None if failed
        """
        logger.info(
            f"Evaluating {entry.owner}/{entry.name}",
            extra={"model": model, "target_jdk": target_jdk},
        )

        # Use provided agent or default
        eval_agent = agent or self._agent
        if eval_agent is None:
            logger.error("No agent configured")
            return None

        # Clone repository
        repo_path = self._clone_repository(entry)
        if repo_path is None:
            return None

        try:
            # Verify baseline
            baseline_ok, baseline_coverage = self._verify_baseline(repo_path)
            if not baseline_ok:
                logger.warning(f"Skipping {entry.name}: baseline failed")
                return None

            # Run agent
            agent_result = eval_agent.run(
                repository_path=repo_path,
                target_jdk=target_jdk,
                max_steps=self.config.evaluation.max_steps,
            )

            # Verify post-migration
            build_success, tests_pass, final_coverage = self._verify_post_migration(
                repo_path, target_jdk
            )

            # Compute metrics
            metrics = compute_run_metrics(
                repository=f"{entry.owner}/{entry.name}",
                model=model,
                target_jdk=target_jdk,
                agent_result=agent_result,
                baseline_coverage=baseline_coverage,
                final_coverage=final_coverage,
                build_success=build_success,
                tests_pass=tests_pass,
                coverage_threshold=self.config.evaluation.coverage_delta_threshold,
            )

            # Build result
            result = EvaluationResult(
                repository=entry,
                model=model,
                target_jdk=target_jdk,
                agent_result=agent_result,
                verification={
                    "build_success": build_success,
                    "tests_pass": tests_pass,
                    "baseline_coverage": baseline_coverage,
                    "final_coverage": final_coverage,
                },
                metrics=metrics,
                baseline_coverage=baseline_coverage,
                final_coverage=final_coverage,
            )

            self.results.append(result)

            # Save to database
            self._save_result(result)

            logger.info(
                f"Evaluation complete: {entry.name}",
                extra={
                    "success": metrics.success,
                    "pass_gate": metrics.pass_gate,
                    "cost": f"${metrics.cost_usd:.4f}",
                },
            )

            return result

        finally:
            # Cleanup
            try:
                shutil.rmtree(repo_path)
            except Exception:
                pass

    def _save_result(self, result: EvaluationResult) -> None:
        """Save result to database.

        Args:
            result: Evaluation result
        """
        try:
            db = get_database()

            # Insert run record
            db.insert_run(
                run_id=f"{result.repository.owner}_{result.repository.name}_{result.model}_{result.target_jdk}",
                model=result.model,
                target_jdk=result.target_jdk,
                timestamp=result.timestamp.isoformat(),
            )

            # Insert result
            db.insert_result(
                repository=f"{result.repository.owner}/{result.repository.name}",
                model=result.model,
                target_jdk=result.target_jdk,
                success=result.metrics.success,
                pass_gate=result.metrics.pass_gate,
                steps=result.metrics.steps_taken,
                input_tokens=result.metrics.input_tokens,
                output_tokens=result.metrics.output_tokens,
                cost_usd=result.metrics.cost_usd,
                duration_seconds=result.metrics.duration_seconds,
                baseline_coverage=result.baseline_coverage,
                final_coverage=result.final_coverage,
            )

        except Exception as e:
            logger.warning(f"Failed to save result to database: {e}")

    def evaluate_dataset(
        self,
        entries: list[RepositoryEntry],
        model: str,
        target_jdk: int,
        agent: BaseAgent | None = None,
        max_entries: int | None = None,
    ) -> Iterator[EvaluationResult]:
        """Evaluate multiple repositories.

        Args:
            entries: List of repository entries
            model: Model name
            target_jdk: Target JDK version
            agent: Agent to use
            max_entries: Maximum entries to evaluate

        Yields:
            EvaluationResult for each evaluation
        """
        entries_to_eval = entries[:max_entries] if max_entries else entries

        logger.info(
            f"Starting evaluation of {len(entries_to_eval)} repositories",
            extra={"model": model, "target_jdk": target_jdk},
        )

        for i, entry in enumerate(entries_to_eval, 1):
            logger.info(f"Progress: {i}/{len(entries_to_eval)}")

            result = self.evaluate_single(
                entry=entry,
                model=model,
                target_jdk=target_jdk,
                agent=agent,
            )

            if result:
                yield result

    def get_aggregate_metrics(
        self,
        model: str | None = None,
        target_jdk: int | None = None,
    ) -> AggregateMetrics | None:
        """Compute aggregate metrics for results.

        Args:
            model: Filter by model (None for all)
            target_jdk: Filter by target JDK (None for all)

        Returns:
            AggregateMetrics or None if no matching results
        """
        # Filter results
        filtered = [r.metrics for r in self.results]
        if model:
            filtered = [m for m in filtered if m.model == model]
        if target_jdk:
            filtered = [m for m in filtered if m.target_jdk == target_jdk]

        if not filtered:
            return None

        return compute_aggregate_metrics(
            runs=filtered,
            model=model or "all",
            target_jdk=target_jdk or 0,
        )

    def save_results(self, output_path: str | Path) -> None:
        """Save all results to JSON file.

        Args:
            output_path: Output file path
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "results": [r.to_dict() for r in self.results],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "total_evaluations": len(self.results),
        }

        with output_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        logger.info(
            f"Saved {len(self.results)} results to {output_path}",
        )


__all__ = [
    "EvaluationResult",
    "Evaluator",
]
