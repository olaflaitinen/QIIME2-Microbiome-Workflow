"""
Maven build utilities for FreshBrew.

This module provides utilities for executing Maven builds, parsing build
output, and managing JDK version switching. It supports the evaluation
protocol's need to verify builds across JDK 8, 17, and 21.

Key Features:
    - JDK version switching via JAVA_HOME
    - Maven lifecycle execution (clean, compile, verify)
    - Build log parsing for errors and test results
    - Surefire/Failsafe report parsing

Example:
    >>> from freshbrew.dataset.maven_utils import MavenRunner
    >>> runner = MavenRunner(jdk8_path="/usr/lib/jvm/java-8")
    >>> result = runner.verify(repo_path, jdk_version=8)
    >>> print(result.success, result.test_count)

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from __future__ import annotations

import os
import re
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defusedxml import ElementTree as DefusedET

from freshbrew.utils.logging_config import get_logger
from freshbrew.utils.validation import validate_jdk_version, validate_path

logger = get_logger(__name__)


@dataclass
class TestResult:
    """Individual test execution result.

    Attributes:
        name: Test name (class.method)
        classname: Test class name
        time: Execution time in seconds
        status: Status (passed, failed, error, skipped)
        failure_message: Failure message if failed
        failure_type: Exception type if failed
    """

    name: str
    classname: str
    time: float = 0.0
    status: str = "passed"
    failure_message: str | None = None
    failure_type: str | None = None


@dataclass
class TestSuiteResult:
    """Test suite execution results.

    Attributes:
        name: Suite name
        tests: Total test count
        failures: Failed test count
        errors: Error count
        skipped: Skipped test count
        time: Total execution time
        test_cases: Individual test results
    """

    name: str
    tests: int = 0
    failures: int = 0
    errors: int = 0
    skipped: int = 0
    time: float = 0.0
    test_cases: list[TestResult] = field(default_factory=list)

    @property
    def passed(self) -> int:
        """Number of passed tests."""
        return self.tests - self.failures - self.errors - self.skipped

    @property
    def success(self) -> bool:
        """Whether all tests passed."""
        return self.failures == 0 and self.errors == 0


@dataclass
class MavenBuildResult:
    """Maven build execution result.

    Attributes:
        success: Whether the build succeeded
        exit_code: Process exit code
        stdout: Standard output content
        stderr: Standard error content
        duration_seconds: Build duration
        jdk_version: JDK version used
        phase: Maven phase executed
        compilation_errors: List of compilation error messages
        test_results: Aggregated test results
        timestamp: Build timestamp
    """

    success: bool
    exit_code: int
    stdout: str
    stderr: str
    duration_seconds: float
    jdk_version: int
    phase: str
    compilation_errors: list[str] = field(default_factory=list)
    test_results: TestSuiteResult | None = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def test_count(self) -> int:
        """Total test count."""
        return self.test_results.tests if self.test_results else 0

    @property
    def tests_passed(self) -> bool:
        """Whether all tests passed."""
        return self.test_results.success if self.test_results else True


class MavenRunner:
    """Maven build executor with JDK management.

    Executes Maven builds with proper JDK version configuration
    and parses build output for structured results.

    Attributes:
        jdk_paths: Dictionary mapping JDK versions to installation paths
        maven_options: Default Maven command-line options
        timeout: Build timeout in seconds
    """

    # Regex patterns for log parsing
    COMPILATION_ERROR_PATTERN = re.compile(
        r"\[ERROR\]\s+(.+\.java):\[(\d+),(\d+)\]\s+(.+)"
    )
    BUILD_SUCCESS_PATTERN = re.compile(r"BUILD SUCCESS")
    BUILD_FAILURE_PATTERN = re.compile(r"BUILD FAILURE")
    TEST_SUMMARY_PATTERN = re.compile(
        r"Tests run:\s*(\d+),\s*Failures:\s*(\d+),\s*Errors:\s*(\d+),\s*Skipped:\s*(\d+)"
    )

    def __init__(
        self,
        jdk8_path: str | Path | None = None,
        jdk17_path: str | Path | None = None,
        jdk21_path: str | Path | None = None,
        timeout: int = 600,
        maven_options: list[str] | None = None,
    ) -> None:
        """Initialize Maven runner.

        Args:
            jdk8_path: Path to JDK 8 installation
            jdk17_path: Path to JDK 17 installation
            jdk21_path: Path to JDK 21 installation
            timeout: Build timeout in seconds
            maven_options: Additional Maven command-line options
        """
        self.jdk_paths: dict[int, Path] = {}

        # Validate and store JDK paths
        if jdk8_path:
            self.jdk_paths[8] = validate_path(jdk8_path, must_exist=True, must_be_dir=True)
        if jdk17_path:
            self.jdk_paths[17] = validate_path(jdk17_path, must_exist=True, must_be_dir=True)
        if jdk21_path:
            self.jdk_paths[21] = validate_path(jdk21_path, must_exist=True, must_be_dir=True)

        # Check environment variables for JDK paths
        for version, env_var in [(8, "JAVA8_HOME"), (17, "JAVA17_HOME"), (21, "JAVA21_HOME")]:
            if version not in self.jdk_paths:
                env_path = os.environ.get(env_var)
                if env_path:
                    try:
                        self.jdk_paths[version] = validate_path(
                            env_path, must_exist=True, must_be_dir=True
                        )
                    except Exception as e:
                        logger.warning(f"Invalid {env_var}: {e}")

        self.timeout = timeout
        self.maven_options = maven_options or [
            "-B",  # Batch mode
            "-q",  # Quiet output (reduce noise)
            "-Dstyle.color=never",  # Disable ANSI colors
        ]

        logger.debug(
            "Initialized MavenRunner",
            extra={"jdk_versions": list(self.jdk_paths.keys()), "timeout": timeout},
        )

    def _get_java_home(self, jdk_version: int) -> Path:
        """Get JAVA_HOME for a JDK version.

        Args:
            jdk_version: JDK version (8, 17, or 21)

        Returns:
            Path to JDK installation

        Raises:
            ValueError: If JDK version not configured
        """
        validate_jdk_version(jdk_version)

        if jdk_version not in self.jdk_paths:
            raise ValueError(
                f"JDK {jdk_version} path not configured. "
                f"Available: {list(self.jdk_paths.keys())}"
            )

        return self.jdk_paths[jdk_version]

    def _build_environment(self, jdk_version: int) -> dict[str, str]:
        """Build environment variables for Maven execution.

        Args:
            jdk_version: JDK version to use

        Returns:
            Environment dictionary
        """
        env = os.environ.copy()

        java_home = self._get_java_home(jdk_version)
        env["JAVA_HOME"] = str(java_home)

        # Update PATH to include JDK bin
        java_bin = java_home / "bin"
        current_path = env.get("PATH", "")
        env["PATH"] = f"{java_bin}{os.pathsep}{current_path}"

        # Maven options
        env["MAVEN_OPTS"] = env.get("MAVEN_OPTS", "") + " -Xmx2g"

        return env

    def _parse_surefire_reports(self, project_path: Path) -> TestSuiteResult | None:
        """Parse Surefire/Failsafe XML test reports.

        Args:
            project_path: Path to Maven project

        Returns:
            Aggregated test results or None if no reports found
        """
        report_dirs = [
            project_path / "target" / "surefire-reports",
            project_path / "target" / "failsafe-reports",
        ]

        # Also check submodules
        for pom_path in project_path.rglob("pom.xml"):
            module_path = pom_path.parent
            report_dirs.extend([
                module_path / "target" / "surefire-reports",
                module_path / "target" / "failsafe-reports",
            ])

        all_tests: list[TestResult] = []
        total_time = 0.0

        for report_dir in report_dirs:
            if not report_dir.exists():
                continue

            for xml_file in report_dir.glob("TEST-*.xml"):
                try:
                    tree = DefusedET.parse(str(xml_file))
                    root = tree.getroot()

                    suite_time = float(root.get("time", 0))
                    total_time += suite_time

                    for testcase in root.findall(".//testcase"):
                        name = testcase.get("name", "unknown")
                        classname = testcase.get("classname", "unknown")
                        time_val = float(testcase.get("time", 0))

                        status = "passed"
                        failure_msg = None
                        failure_type = None

                        failure = testcase.find("failure")
                        error = testcase.find("error")
                        skipped = testcase.find("skipped")

                        if failure is not None:
                            status = "failed"
                            failure_msg = failure.get("message")
                            failure_type = failure.get("type")
                        elif error is not None:
                            status = "error"
                            failure_msg = error.get("message")
                            failure_type = error.get("type")
                        elif skipped is not None:
                            status = "skipped"

                        all_tests.append(TestResult(
                            name=name,
                            classname=classname,
                            time=time_val,
                            status=status,
                            failure_message=failure_msg,
                            failure_type=failure_type,
                        ))

                except ET.ParseError as e:
                    logger.warning(f"Failed to parse test report {xml_file}: {e}")

        if not all_tests:
            return None

        return TestSuiteResult(
            name="aggregated",
            tests=len(all_tests),
            failures=sum(1 for t in all_tests if t.status == "failed"),
            errors=sum(1 for t in all_tests if t.status == "error"),
            skipped=sum(1 for t in all_tests if t.status == "skipped"),
            time=total_time,
            test_cases=all_tests,
        )

    def _parse_compilation_errors(self, output: str) -> list[str]:
        """Extract compilation errors from Maven output.

        Args:
            output: Maven stdout/stderr content

        Returns:
            List of compilation error messages
        """
        errors: list[str] = []

        for match in self.COMPILATION_ERROR_PATTERN.finditer(output):
            file_path = match.group(1)
            line = match.group(2)
            col = match.group(3)
            message = match.group(4)
            errors.append(f"{file_path}:{line}:{col}: {message}")

        return errors

    def execute(
        self,
        project_path: Path,
        jdk_version: int,
        goals: list[str],
        extra_options: list[str] | None = None,
    ) -> MavenBuildResult:
        """Execute Maven with specified goals.

        Args:
            project_path: Path to Maven project
            jdk_version: JDK version to use
            goals: Maven goals to execute
            extra_options: Additional command-line options

        Returns:
            MavenBuildResult with execution details
        """
        project_path = validate_path(project_path, must_exist=True, must_be_dir=True)
        validate_jdk_version(jdk_version)

        # Build command
        cmd = ["mvn", *self.maven_options]
        if extra_options:
            cmd.extend(extra_options)
        cmd.extend(goals)

        # Build environment
        env = self._build_environment(jdk_version)

        logger.info(
            "Executing Maven build",
            extra={
                "project": str(project_path),
                "jdk": jdk_version,
                "goals": goals,
            },
        )

        start_time = datetime.now(timezone.utc)

        try:
            result = subprocess.run(
                cmd,
                cwd=project_path,
                env=env,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )

            duration = (datetime.now(timezone.utc) - start_time).total_seconds()

            # Determine success
            success = result.returncode == 0 and self.BUILD_SUCCESS_PATTERN.search(
                result.stdout + result.stderr
            )

            # Parse errors
            combined_output = result.stdout + "\n" + result.stderr
            compilation_errors = self._parse_compilation_errors(combined_output)

            # Parse test results if tests were run
            test_results = None
            if "test" in goals or "verify" in goals:
                test_results = self._parse_surefire_reports(project_path)

            build_result = MavenBuildResult(
                success=bool(success),
                exit_code=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
                duration_seconds=duration,
                jdk_version=jdk_version,
                phase=goals[-1] if goals else "unknown",
                compilation_errors=compilation_errors,
                test_results=test_results,
            )

            logger.info(
                "Maven build completed",
                extra={
                    "success": build_result.success,
                    "duration_seconds": duration,
                    "test_count": build_result.test_count,
                    "errors": len(compilation_errors),
                },
            )

            return build_result

        except subprocess.TimeoutExpired:
            duration = (datetime.now(timezone.utc) - start_time).total_seconds()
            logger.warning(
                "Maven build timed out",
                extra={"project": str(project_path), "timeout": self.timeout},
            )
            return MavenBuildResult(
                success=False,
                exit_code=-1,
                stdout="",
                stderr=f"Build timed out after {self.timeout} seconds",
                duration_seconds=duration,
                jdk_version=jdk_version,
                phase=goals[-1] if goals else "unknown",
            )

    def clean(self, project_path: Path, jdk_version: int = 8) -> MavenBuildResult:
        """Execute mvn clean.

        Args:
            project_path: Path to Maven project
            jdk_version: JDK version to use

        Returns:
            MavenBuildResult
        """
        return self.execute(project_path, jdk_version, ["clean"])

    def compile(
        self,
        project_path: Path,
        jdk_version: int,
        clean: bool = True,
    ) -> MavenBuildResult:
        """Execute mvn compile.

        Args:
            project_path: Path to Maven project
            jdk_version: JDK version to use
            clean: Whether to run clean first

        Returns:
            MavenBuildResult
        """
        goals = ["clean", "compile"] if clean else ["compile"]
        return self.execute(project_path, jdk_version, goals)

    def verify(
        self,
        project_path: Path,
        jdk_version: int,
        clean: bool = True,
    ) -> MavenBuildResult:
        """Execute mvn verify (compile + test).

        Args:
            project_path: Path to Maven project
            jdk_version: JDK version to use
            clean: Whether to run clean first

        Returns:
            MavenBuildResult
        """
        goals = ["clean", "verify"] if clean else ["verify"]
        return self.execute(project_path, jdk_version, goals)

    def get_pom_info(self, project_path: Path) -> dict[str, Any]:
        """Parse pom.xml for project information.

        Args:
            project_path: Path to Maven project

        Returns:
            Dictionary with project metadata
        """
        pom_path = project_path / "pom.xml"
        if not pom_path.exists():
            return {}

        try:
            tree = DefusedET.parse(str(pom_path))
            root = tree.getroot()

            # Handle namespace
            ns = {"m": "http://maven.apache.org/POM/4.0.0"}
            ns_prefix = "{http://maven.apache.org/POM/4.0.0}"

            def find_text(element: str) -> str | None:
                # Try with namespace
                elem = root.find(f"m:{element}", ns)
                if elem is None:
                    # Try without namespace
                    elem = root.find(element)
                return elem.text if elem is not None else None

            # Extract basic info
            info: dict[str, Any] = {
                "group_id": find_text("groupId"),
                "artifact_id": find_text("artifactId"),
                "version": find_text("version"),
                "packaging": find_text("packaging") or "jar",
                "name": find_text("name"),
            }

            # Count modules
            modules = root.findall(f"{ns_prefix}modules/{ns_prefix}module") or root.findall(
                "modules/module"
            )
            info["modules"] = [m.text for m in modules if m.text]
            info["module_count"] = len(info["modules"])

            # Count dependencies
            deps = root.findall(f"{ns_prefix}dependencies/{ns_prefix}dependency") or root.findall(
                "dependencies/dependency"
            )
            info["dependency_count"] = len(deps)

            return info

        except ET.ParseError as e:
            logger.warning(f"Failed to parse pom.xml: {e}")
            return {}


__all__ = [
    "MavenBuildResult",
    "MavenRunner",
    "TestResult",
    "TestSuiteResult",
]
