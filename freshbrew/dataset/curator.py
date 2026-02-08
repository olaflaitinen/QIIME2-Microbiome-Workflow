"""
Dataset curation pipeline for FreshBrew.

This module implements the seven-stage filtering pipeline from the paper
to curate Java repositories suitable for migration evaluation. It orchestrates
the GitHub API, Maven build verification, coverage analysis, and license
checking to produce a high-quality benchmark dataset.

Seven-Stage Pipeline:
    1. Repository Discovery - GitHub API search
    2. Maven Validation - pom.xml verification
    3. Repository Checkout - Clone to local
    4. JDK 8 Build - Baseline verification
    5. JDK 17 Failure - Migration need verification
    6. Coverage Analysis - 50% threshold
    7. License Validation - Permissive check

Example:
    >>> from freshbrew.dataset import DatasetCurator
    >>> from freshbrew.config import load_config
    >>> config = load_config()
    >>> curator = DatasetCurator(config)
    >>> entries = list(curator.curate(max_repos=100))
    >>> curator.save_dataset(entries, "dataset.jsonl")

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

from freshbrew.config import FreshBrewConfig, load_config
from freshbrew.dataset.coverage import CoverageReport, JaCoCoParser
from freshbrew.dataset.github_api import GitHubClient
from freshbrew.dataset.license_check import LicenseChecker, LicenseInfo
from freshbrew.dataset.maven_utils import MavenBuildResult, MavenRunner
from freshbrew.dataset.metadata import MetadataExtractor, RepositoryMetadata
from freshbrew.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class RepositoryEntry:
    """Complete repository entry for the dataset.

    Contains all information about a curated repository including
    build results, coverage data, and metadata.

    Attributes:
        url: GitHub repository URL
        owner: Repository owner
        name: Repository name
        stars: Star count
        forks: Fork count
        description: Repository description
        commit_sha: Commit SHA used for evaluation
        last_commit_date: Last commit timestamp
        license_spdx: SPDX license identifier
        lines_of_code: Total lines of Java code
        java_file_count: Number of Java files
        test_file_count: Number of test files
        external_dependencies: Number of external dependencies
        maven_modules: Number of Maven modules
        baseline_coverage: JDK 8 test coverage percentage
        jdk8_build_success: Whether JDK 8 build succeeded
        jdk17_build_success: Whether JDK 17 build succeeded
        jdk17_failure_reason: Reason for JDK 17 failure
        curated_at: Curation timestamp
    """

    url: str
    owner: str
    name: str
    stars: int = 0
    forks: int = 0
    description: str = ""
    commit_sha: str = ""
    last_commit_date: str = ""
    license_spdx: str = ""
    lines_of_code: int = 0
    java_file_count: int = 0
    test_file_count: int = 0
    external_dependencies: int = 0
    maven_modules: int = 0
    baseline_coverage: float = 0.0
    jdk8_build_success: bool = False
    jdk17_build_success: bool = False
    jdk17_failure_reason: str = ""
    curated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return asdict(self)

    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict())


class DatasetCurator:
    """Seven-stage dataset curation pipeline.

    Implements the complete curation methodology from the paper,
    filtering Java repositories through progressive quality gates.

    Attributes:
        config: FreshBrew configuration
        github: GitHub API client
        maven: Maven build runner
        license_checker: License validation
        metadata_extractor: Metadata extraction
        jacoco_parser: Coverage analysis
    """

    def __init__(
        self,
        config: FreshBrewConfig | None = None,
        work_dir: Path | None = None,
    ) -> None:
        """Initialize curator.

        Args:
            config: FreshBrew configuration. Loads default if None.
            work_dir: Working directory for cloned repos. Uses temp dir if None.
        """
        self.config = config or load_config()

        # Initialize components
        self.github = GitHubClient(
            token=self.config.dataset.get_github_token(),
        )
        self.maven = MavenRunner(
            jdk8_path=self.config.evaluation.jdk8_path or None,
            jdk17_path=self.config.evaluation.jdk17_path or None,
            jdk21_path=self.config.evaluation.jdk21_path or None,
        )
        self.license_checker = LicenseChecker(
            whitelist=set(self.config.dataset.license_whitelist),
        )
        self.metadata_extractor = MetadataExtractor()
        self.jacoco_parser = JaCoCoParser()

        # Working directory
        self.work_dir = work_dir or Path(tempfile.mkdtemp(prefix="freshbrew_"))
        self.work_dir.mkdir(parents=True, exist_ok=True)

        # Statistics
        self.stats = {
            "total_searched": 0,
            "passed_maven_check": 0,
            "passed_jdk8_build": 0,
            "passed_jdk17_failure": 0,
            "passed_coverage_check": 0,
            "passed_license_check": 0,
            "final_curated": 0,
        }

        logger.info(
            "Initialized DatasetCurator",
            extra={"work_dir": str(self.work_dir)},
        )

    def _clone_repository(
        self,
        url: str,
        owner: str,
        name: str,
    ) -> Path | None:
        """Clone repository to working directory.

        Args:
            url: Repository URL
            owner: Repository owner
            name: Repository name

        Returns:
            Path to cloned repository or None on failure
        """
        repo_path = self.work_dir / f"{owner}_{name}"

        # Clean up if exists
        if repo_path.exists():
            shutil.rmtree(repo_path)

        try:
            logger.debug(f"Cloning {url}")
            git.Repo.clone_from(
                url,
                repo_path,
                depth=1,  # Shallow clone
                single_branch=True,
            )
            return repo_path

        except git.GitCommandError as e:
            logger.warning(f"Failed to clone {url}: {e}")
            return None

    def _check_maven_structure(self, repo_path: Path) -> bool:
        """Check for valid Maven project structure.

        Args:
            repo_path: Path to repository

        Returns:
            True if valid Maven project
        """
        pom_path = repo_path / "pom.xml"
        gradle_path = repo_path / "build.gradle"
        gradle_kts_path = repo_path / "build.gradle.kts"

        # Must have pom.xml
        if not pom_path.exists():
            return False

        # Reject hybrid projects with Gradle
        if gradle_path.exists() or gradle_kts_path.exists():
            return False

        return True

    def _run_jdk8_build(
        self,
        repo_path: Path,
    ) -> tuple[bool, MavenBuildResult | None]:
        """Run JDK 8 build verification.

        Args:
            repo_path: Path to repository

        Returns:
            Tuple of (success, build_result)
        """
        try:
            result = self.maven.verify(repo_path, jdk_version=8)
            return result.success and result.tests_passed, result
        except Exception as e:
            logger.warning(f"JDK 8 build failed: {e}")
            return False, None

    def _run_jdk17_build(
        self,
        repo_path: Path,
    ) -> tuple[bool, str, MavenBuildResult | None]:
        """Run JDK 17 build to verify failure.

        Args:
            repo_path: Path to repository

        Returns:
            Tuple of (success, failure_reason, build_result)
        """
        try:
            result = self.maven.verify(repo_path, jdk_version=17)

            if result.success and result.tests_passed:
                # Already compatible, no migration needed
                return True, "", result

            # Categorize failure
            failure_reason = "unknown"
            if result.compilation_errors:
                failure_reason = "compilation_error"
            elif result.test_results and not result.test_results.success:
                failure_reason = "test_failure"
            elif not result.success:
                failure_reason = "build_failure"

            return False, failure_reason, result

        except Exception as e:
            logger.warning(f"JDK 17 build check failed: {e}")
            return False, str(e), None

    def _check_coverage(
        self,
        repo_path: Path,
    ) -> tuple[float, CoverageReport | None]:
        """Check test coverage meets threshold.

        Args:
            repo_path: Path to repository

        Returns:
            Tuple of (coverage_percent, report)
        """
        try:
            report = self.jacoco_parser.parse_aggregate(repo_path)
            if report:
                return report.line_coverage_percent, report
            return 0.0, None
        except Exception as e:
            logger.warning(f"Coverage check failed: {e}")
            return 0.0, None

    def _cleanup_repo(self, repo_path: Path) -> None:
        """Clean up cloned repository.

        Args:
            repo_path: Path to repository
        """
        try:
            if repo_path.exists():
                shutil.rmtree(repo_path)
        except Exception as e:
            logger.warning(f"Failed to clean up {repo_path}: {e}")

    def curate_single(
        self,
        repo_data: dict[str, Any],
    ) -> RepositoryEntry | None:
        """Curate a single repository through all stages.

        Args:
            repo_data: GitHub API repository data

        Returns:
            RepositoryEntry if passed all gates, None otherwise
        """
        url = repo_data.get("html_url", "")
        owner = repo_data.get("owner", {}).get("login", "")
        name = repo_data.get("name", "")
        full_name = f"{owner}/{name}"

        logger.info(f"Curating repository: {full_name}")
        self.stats["total_searched"] += 1

        # Stage 1: Clone repository
        repo_path = self._clone_repository(url, owner, name)
        if not repo_path:
            return None

        try:
            # Stage 2: Maven validation
            if not self._check_maven_structure(repo_path):
                logger.debug(f"Skipping {full_name}: Not a valid Maven project")
                return None
            self.stats["passed_maven_check"] += 1

            # Stage 3: JDK 8 build
            jdk8_success, jdk8_result = self._run_jdk8_build(repo_path)
            if not jdk8_success:
                logger.debug(f"Skipping {full_name}: JDK 8 build failed")
                return None
            self.stats["passed_jdk8_build"] += 1

            # Stage 4: JDK 17 failure verification
            jdk17_success, failure_reason, jdk17_result = self._run_jdk17_build(repo_path)
            if jdk17_success:
                logger.debug(f"Skipping {full_name}: Already compatible with JDK 17")
                return None
            self.stats["passed_jdk17_failure"] += 1

            # Stage 5: Coverage check
            coverage, coverage_report = self._check_coverage(repo_path)
            if coverage < self.config.dataset.min_coverage:
                logger.debug(
                    f"Skipping {full_name}: Coverage {coverage:.1f}% < {self.config.dataset.min_coverage}%"
                )
                return None
            self.stats["passed_coverage_check"] += 1

            # Stage 6: License check
            license_info: LicenseInfo = self.license_checker.check_license(repo_path)
            if not license_info.is_permissive:
                logger.debug(
                    f"Skipping {full_name}: License not permissive ({license_info.spdx_id})"
                )
                return None
            self.stats["passed_license_check"] += 1

            # Stage 7: Extract metadata
            metadata: RepositoryMetadata = self.metadata_extractor.extract(repo_path)

            # Build entry
            entry = RepositoryEntry(
                url=url,
                owner=owner,
                name=name,
                stars=repo_data.get("stargazers_count", 0),
                forks=repo_data.get("forks_count", 0),
                description=repo_data.get("description", "") or "",
                commit_sha=metadata.last_commit_sha,
                last_commit_date=metadata.last_commit_date.isoformat()
                if metadata.last_commit_date
                else "",
                license_spdx=license_info.spdx_id or "",
                lines_of_code=metadata.lines_of_code,
                java_file_count=metadata.java_file_count,
                test_file_count=metadata.test_file_count,
                external_dependencies=metadata.external_dependency_count,
                maven_modules=metadata.module_count,
                baseline_coverage=coverage,
                jdk8_build_success=True,
                jdk17_build_success=False,
                jdk17_failure_reason=failure_reason,
            )

            self.stats["final_curated"] += 1
            logger.info(
                f"Curated: {full_name}",
                extra={
                    "stars": entry.stars,
                    "coverage": f"{coverage:.1f}%",
                    "loc": entry.lines_of_code,
                },
            )

            return entry

        finally:
            self._cleanup_repo(repo_path)

    def curate(
        self,
        max_repos: int | None = None,
    ) -> Iterator[RepositoryEntry]:
        """Run the full curation pipeline.

        Args:
            max_repos: Maximum repositories to curate. None for unlimited.

        Yields:
            RepositoryEntry for each successfully curated repository
        """
        curated_count = 0
        target = max_repos or self.config.dataset.max_repositories or None

        logger.info(
            "Starting dataset curation",
            extra={"min_stars": self.config.dataset.min_stars, "target": target},
        )

        for repo_data in self.github.search_java_repositories(
            min_stars=self.config.dataset.min_stars,
        ):
            if target and curated_count >= target:
                break

            entry = self.curate_single(repo_data)
            if entry:
                curated_count += 1
                yield entry

        logger.info(
            "Curation complete",
            extra={
                "curated": curated_count,
                **self.stats,
            },
        )

    def save_dataset(
        self,
        entries: list[RepositoryEntry],
        output_path: str | Path,
    ) -> None:
        """Save curated dataset to JSONL file.

        Args:
            entries: List of curated entries
            output_path: Output file path
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as f:
            for entry in entries:
                f.write(entry.to_json())
                f.write("\n")

        logger.info(
            "Saved dataset",
            extra={"path": str(output_path), "entries": len(entries)},
        )

    def load_dataset(self, input_path: str | Path) -> list[RepositoryEntry]:
        """Load dataset from JSONL file.

        Args:
            input_path: Input file path

        Returns:
            List of repository entries
        """
        input_path = Path(input_path)
        entries: list[RepositoryEntry] = []

        with input_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data = json.loads(line)
                    entries.append(RepositoryEntry(**data))

        logger.info(
            "Loaded dataset",
            extra={"path": str(input_path), "entries": len(entries)},
        )

        return entries

    def get_statistics(self) -> dict[str, Any]:
        """Get curation statistics.

        Returns:
            Dictionary with pipeline statistics
        """
        return dict(self.stats)


__all__ = [
    "DatasetCurator",
    "RepositoryEntry",
]
