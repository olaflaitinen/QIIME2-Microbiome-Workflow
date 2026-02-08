"""
Repository metadata extraction for FreshBrew.

This module provides utilities for extracting comprehensive metadata
from Java repositories, including code metrics, dependency information,
and project characteristics used for dataset analysis.

Key Features:
    - Java file and line counting
    - Maven dependency tree extraction
    - Test file detection
    - Repository statistics aggregation

Example:
    >>> from freshbrew.dataset.metadata import MetadataExtractor
    >>> extractor = MetadataExtractor()
    >>> metadata = extractor.extract(repo_path)
    >>> print(metadata.lines_of_code, metadata.java_file_count)

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from freshbrew.utils.logging_config import get_logger
from freshbrew.utils.validation import validate_path

logger = get_logger(__name__)


@dataclass
class DependencyInfo:
    """Maven dependency information.

    Attributes:
        group_id: Maven group ID
        artifact_id: Maven artifact ID
        version: Dependency version
        scope: Maven scope (compile, test, runtime, etc.)
        is_optional: Whether dependency is optional
    """

    group_id: str
    artifact_id: str
    version: str = ""
    scope: str = "compile"
    is_optional: bool = False

    @property
    def coordinate(self) -> str:
        """Maven coordinate string."""
        return f"{self.group_id}:{self.artifact_id}:{self.version}"


@dataclass
class RepositoryMetadata:
    """Comprehensive repository metadata.

    Attributes:
        path: Repository path
        java_file_count: Number of .java files
        lines_of_code: Total lines of Java code
        test_file_count: Number of test files
        test_lines: Lines in test files
        source_lines: Lines in source files (non-test)
        maven_modules: List of Maven module names
        dependencies: List of direct dependencies
        external_dependency_count: Number of external dependencies
        last_commit_sha: Latest commit SHA
        last_commit_date: Latest commit timestamp
    """

    path: Path
    java_file_count: int = 0
    lines_of_code: int = 0
    test_file_count: int = 0
    test_lines: int = 0
    source_lines: int = 0
    maven_modules: list[str] = field(default_factory=list)
    dependencies: list[DependencyInfo] = field(default_factory=list)
    external_dependency_count: int = 0
    last_commit_sha: str = ""
    last_commit_date: datetime | None = None

    @property
    def module_count(self) -> int:
        """Number of Maven modules."""
        return len(self.maven_modules)

    @property
    def dependency_count(self) -> int:
        """Number of dependencies."""
        return len(self.dependencies)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization.

        Returns:
            Dictionary with all metadata fields
        """
        return {
            "path": str(self.path),
            "java_file_count": self.java_file_count,
            "lines_of_code": self.lines_of_code,
            "test_file_count": self.test_file_count,
            "test_lines": self.test_lines,
            "source_lines": self.source_lines,
            "module_count": self.module_count,
            "maven_modules": self.maven_modules,
            "external_dependency_count": self.external_dependency_count,
            "dependency_count": self.dependency_count,
            "last_commit_sha": self.last_commit_sha,
            "last_commit_date": self.last_commit_date.isoformat() if self.last_commit_date else None,
        }


class MetadataExtractor:
    """Repository metadata extraction utility.

    Extracts comprehensive metadata from Java/Maven repositories
    including code metrics, dependencies, and version control info.
    """

    # Patterns for test files
    TEST_PATTERNS = [
        "**/src/test/**/*.java",
        "**/test/**/*.java",
        "**/*Test.java",
        "**/*Tests.java",
        "**/*TestCase.java",
        "**/Test*.java",
    ]

    def __init__(self) -> None:
        """Initialize metadata extractor."""
        logger.debug("Initialized MetadataExtractor")

    def _count_lines(self, file_path: Path) -> int:
        """Count lines in a file.

        Args:
            file_path: Path to file

        Returns:
            Line count
        """
        try:
            with file_path.open("r", encoding="utf-8", errors="replace") as f:
                return sum(1 for _ in f)
        except Exception:
            return 0

    def _is_test_file(self, file_path: Path, repo_path: Path) -> bool:
        """Check if file is a test file.

        Args:
            file_path: Path to file
            repo_path: Repository root path

        Returns:
            True if file is a test file
        """
        relative = file_path.relative_to(repo_path)
        relative_str = str(relative).replace("\\", "/")

        # Check common test locations
        if "/src/test/" in relative_str or "/test/" in relative_str:
            return True

        # Check test naming conventions
        name = file_path.stem
        if name.endswith("Test") or name.endswith("Tests") or name.endswith("TestCase"):
            return True
        if name.startswith("Test"):
            return True

        return False

    def _extract_java_metrics(
        self,
        repo_path: Path,
    ) -> tuple[int, int, int, int, int]:
        """Extract Java file and line metrics.

        Args:
            repo_path: Repository path

        Returns:
            Tuple of (java_files, total_lines, test_files, test_lines, source_lines)
        """
        java_files = 0
        total_lines = 0
        test_files = 0
        test_lines = 0
        source_lines = 0

        for java_file in repo_path.rglob("*.java"):
            # Skip generated files
            if "target" in java_file.parts or "build" in java_file.parts:
                continue
            if "generated" in str(java_file).lower():
                continue

            java_files += 1
            lines = self._count_lines(java_file)
            total_lines += lines

            if self._is_test_file(java_file, repo_path):
                test_files += 1
                test_lines += lines
            else:
                source_lines += lines

        return java_files, total_lines, test_files, test_lines, source_lines

    def _extract_maven_modules(self, repo_path: Path) -> list[str]:
        """Extract Maven module names from POM.

        Args:
            repo_path: Repository path

        Returns:
            List of module names
        """
        modules: list[str] = []
        pom_path = repo_path / "pom.xml"

        if not pom_path.exists():
            return modules

        try:
            from defusedxml import ElementTree as DefusedET

            tree = DefusedET.parse(str(pom_path))
            root = tree.getroot()

            # Handle namespace
            ns_prefix = "{http://maven.apache.org/POM/4.0.0}"

            # Find modules
            for module_elem in root.findall(f"{ns_prefix}modules/{ns_prefix}module"):
                if module_elem.text:
                    modules.append(module_elem.text)

            # Try without namespace
            if not modules:
                for module_elem in root.findall("modules/module"):
                    if module_elem.text:
                        modules.append(module_elem.text)

        except Exception as e:
            logger.debug(f"Failed to extract modules from POM: {e}")

        return modules

    def _extract_dependencies(self, repo_path: Path) -> list[DependencyInfo]:
        """Extract dependencies from POM.

        Args:
            repo_path: Repository path

        Returns:
            List of dependencies
        """
        deps: list[DependencyInfo] = []
        pom_path = repo_path / "pom.xml"

        if not pom_path.exists():
            return deps

        try:
            from defusedxml import ElementTree as DefusedET

            tree = DefusedET.parse(str(pom_path))
            root = tree.getroot()

            # Handle namespace
            ns_prefix = "{http://maven.apache.org/POM/4.0.0}"

            def find_text(parent: Any, name: str) -> str:
                elem = parent.find(f"{ns_prefix}{name}")
                if elem is None:
                    elem = parent.find(name)
                return elem.text if elem is not None and elem.text else ""

            # Find dependencies
            dep_elems = root.findall(f"{ns_prefix}dependencies/{ns_prefix}dependency")
            if not dep_elems:
                dep_elems = root.findall("dependencies/dependency")

            for dep_elem in dep_elems:
                group_id = find_text(dep_elem, "groupId")
                artifact_id = find_text(dep_elem, "artifactId")
                version = find_text(dep_elem, "version")
                scope = find_text(dep_elem, "scope") or "compile"
                optional = find_text(dep_elem, "optional") == "true"

                if group_id and artifact_id:
                    deps.append(DependencyInfo(
                        group_id=group_id,
                        artifact_id=artifact_id,
                        version=version,
                        scope=scope,
                        is_optional=optional,
                    ))

        except Exception as e:
            logger.debug(f"Failed to extract dependencies from POM: {e}")

        return deps

    def _extract_git_info(self, repo_path: Path) -> tuple[str, datetime | None]:
        """Extract Git commit information.

        Args:
            repo_path: Repository path

        Returns:
            Tuple of (commit_sha, commit_date)
        """
        try:
            # Get latest commit SHA
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=repo_path,
                capture_output=True,
                text=True,
                timeout=30,
            )
            sha = result.stdout.strip() if result.returncode == 0 else ""

            # Get commit date
            result = subprocess.run(
                ["git", "log", "-1", "--format=%cI"],
                cwd=repo_path,
                capture_output=True,
                text=True,
                timeout=30,
            )
            date_str = result.stdout.strip() if result.returncode == 0 else ""

            commit_date = None
            if date_str:
                try:
                    commit_date = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
                except ValueError:
                    pass

            return sha, commit_date

        except Exception as e:
            logger.debug(f"Failed to extract git info: {e}")
            return "", None

    def extract(self, repo_path: str | Path) -> RepositoryMetadata:
        """Extract comprehensive metadata from repository.

        Args:
            repo_path: Path to repository

        Returns:
            RepositoryMetadata with extracted information
        """
        repo_path = validate_path(repo_path, must_exist=True, must_be_dir=True)

        logger.debug("Extracting repository metadata", extra={"path": str(repo_path)})

        # Extract code metrics
        java_files, total_lines, test_files, test_lines, source_lines = self._extract_java_metrics(
            repo_path
        )

        # Extract Maven info
        modules = self._extract_maven_modules(repo_path)
        dependencies = self._extract_dependencies(repo_path)

        # Count external dependencies (non-test scope, excluding common internal prefixes)
        external_deps = sum(
            1
            for d in dependencies
            if d.scope != "test"
            and not d.group_id.startswith("${")
        )

        # Extract Git info
        commit_sha, commit_date = self._extract_git_info(repo_path)

        metadata = RepositoryMetadata(
            path=repo_path,
            java_file_count=java_files,
            lines_of_code=total_lines,
            test_file_count=test_files,
            test_lines=test_lines,
            source_lines=source_lines,
            maven_modules=modules,
            dependencies=dependencies,
            external_dependency_count=external_deps,
            last_commit_sha=commit_sha,
            last_commit_date=commit_date,
        )

        logger.info(
            "Extracted repository metadata",
            extra={
                "java_files": java_files,
                "lines_of_code": total_lines,
                "modules": len(modules),
                "dependencies": len(dependencies),
            },
        )

        return metadata


__all__ = [
    "DependencyInfo",
    "MetadataExtractor",
    "RepositoryMetadata",
]
