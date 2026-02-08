"""
JaCoCo coverage analysis for FreshBrew.

This module provides utilities for parsing JaCoCo XML reports and computing
coverage metrics. It supports the coverage preservation gate in the evaluation
protocol, enabling detection of reward hacking through test deletion.

Key Features:
    - JaCoCo XML report parsing
    - Line coverage computation
    - Multi-module coverage aggregation
    - Coverage delta calculation

Example:
    >>> from freshbrew.dataset.coverage import parse_jacoco_report
    >>> report = parse_jacoco_report("target/site/jacoco/jacoco.xml")
    >>> print(f"Coverage: {report.line_coverage_percent:.1f}%")

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from defusedxml import ElementTree as DefusedET

from freshbrew.utils.logging_config import get_logger
from freshbrew.utils.validation import validate_path

logger = get_logger(__name__)


@dataclass
class PackageCoverage:
    """Coverage data for a single package.

    Attributes:
        name: Package name (e.g., "com.example.service")
        covered_lines: Number of covered lines
        missed_lines: Number of missed lines
        covered_branches: Number of covered branches
        missed_branches: Number of missed branches
        covered_methods: Number of covered methods
        missed_methods: Number of missed methods
        covered_classes: Number of covered classes
        missed_classes: Number of missed classes
    """

    name: str
    covered_lines: int = 0
    missed_lines: int = 0
    covered_branches: int = 0
    missed_branches: int = 0
    covered_methods: int = 0
    missed_methods: int = 0
    covered_classes: int = 0
    missed_classes: int = 0

    @property
    def total_lines(self) -> int:
        """Total line count."""
        return self.covered_lines + self.missed_lines

    @property
    def line_coverage_percent(self) -> float:
        """Line coverage percentage."""
        total = self.total_lines
        return (self.covered_lines / total * 100) if total > 0 else 0.0

    @property
    def branch_coverage_percent(self) -> float:
        """Branch coverage percentage."""
        total = self.covered_branches + self.missed_branches
        return (self.covered_branches / total * 100) if total > 0 else 0.0


@dataclass
class CoverageReport:
    """Complete JaCoCo coverage report.

    Attributes:
        source_path: Path to the source report file
        report_name: Report name from XML
        packages: Coverage data per package
        session_id: JaCoCo session identifier
        timestamp: Report generation timestamp
    """

    source_path: Path | None = None
    report_name: str = ""
    packages: list[PackageCoverage] = field(default_factory=list)
    session_id: str = ""
    timestamp: str = ""

    @property
    def covered_lines(self) -> int:
        """Total covered lines across all packages."""
        return sum(p.covered_lines for p in self.packages)

    @property
    def missed_lines(self) -> int:
        """Total missed lines across all packages."""
        return sum(p.missed_lines for p in self.packages)

    @property
    def total_lines(self) -> int:
        """Total lines across all packages."""
        return self.covered_lines + self.missed_lines

    @property
    def line_coverage_percent(self) -> float:
        """Overall line coverage percentage."""
        total = self.total_lines
        return (self.covered_lines / total * 100) if total > 0 else 0.0

    @property
    def covered_branches(self) -> int:
        """Total covered branches."""
        return sum(p.covered_branches for p in self.packages)

    @property
    def missed_branches(self) -> int:
        """Total missed branches."""
        return sum(p.missed_branches for p in self.packages)

    @property
    def branch_coverage_percent(self) -> float:
        """Overall branch coverage percentage."""
        total = self.covered_branches + self.missed_branches
        return (self.covered_branches / total * 100) if total > 0 else 0.0

    @property
    def covered_methods(self) -> int:
        """Total covered methods."""
        return sum(p.covered_methods for p in self.packages)

    @property
    def missed_methods(self) -> int:
        """Total missed methods."""
        return sum(p.missed_methods for p in self.packages)

    @property
    def covered_classes(self) -> int:
        """Total covered classes."""
        return sum(p.covered_classes for p in self.packages)

    @property
    def missed_classes(self) -> int:
        """Total missed classes."""
        return sum(p.missed_classes for p in self.packages)

    @property
    def package_count(self) -> int:
        """Number of packages in report."""
        return len(self.packages)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization.

        Returns:
            Dictionary with coverage metrics
        """
        return {
            "report_name": self.report_name,
            "source_path": str(self.source_path) if self.source_path else None,
            "session_id": self.session_id,
            "timestamp": self.timestamp,
            "summary": {
                "line_coverage_percent": round(self.line_coverage_percent, 2),
                "branch_coverage_percent": round(self.branch_coverage_percent, 2),
                "covered_lines": self.covered_lines,
                "missed_lines": self.missed_lines,
                "total_lines": self.total_lines,
                "covered_branches": self.covered_branches,
                "missed_branches": self.missed_branches,
                "covered_methods": self.covered_methods,
                "missed_methods": self.missed_methods,
                "covered_classes": self.covered_classes,
                "missed_classes": self.missed_classes,
                "package_count": self.package_count,
            },
            "packages": [
                {
                    "name": p.name,
                    "line_coverage_percent": round(p.line_coverage_percent, 2),
                    "covered_lines": p.covered_lines,
                    "missed_lines": p.missed_lines,
                }
                for p in self.packages
            ],
        }


class JaCoCoParser:
    """Parser for JaCoCo XML coverage reports.

    Parses JaCoCo XML report format to extract line, branch, and method
    coverage metrics at package and project level.
    """

    # Counter type mapping
    COUNTER_TYPES = {
        "LINE": ("covered_lines", "missed_lines"),
        "BRANCH": ("covered_branches", "missed_branches"),
        "METHOD": ("covered_methods", "missed_methods"),
        "CLASS": ("covered_classes", "missed_classes"),
    }

    def parse(self, xml_path: Path) -> CoverageReport:
        """Parse JaCoCo XML report file.

        Args:
            xml_path: Path to jacoco.xml file

        Returns:
            CoverageReport with parsed data

        Raises:
            FileNotFoundError: If file doesn't exist
            xml.etree.ElementTree.ParseError: If XML is invalid
        """
        xml_path = validate_path(xml_path, must_exist=True, must_be_file=True)

        logger.debug("Parsing JaCoCo report", extra={"path": str(xml_path)})

        tree = DefusedET.parse(str(xml_path))
        root = tree.getroot()

        # Extract report metadata
        report_name = root.get("name", "")

        # Parse session info
        session_id = ""
        timestamp = ""
        session = root.find("sessioninfo")
        if session is not None:
            session_id = session.get("id", "")
            timestamp = session.get("start", "")

        # Parse packages
        packages: list[PackageCoverage] = []
        for pkg_elem in root.findall("package"):
            pkg_name = pkg_elem.get("name", "").replace("/", ".")
            pkg_coverage = PackageCoverage(name=pkg_name)

            # Parse counters for this package
            for counter in pkg_elem.findall("counter"):
                counter_type = counter.get("type")
                if counter_type in self.COUNTER_TYPES:
                    covered_attr, missed_attr = self.COUNTER_TYPES[counter_type]
                    setattr(
                        pkg_coverage,
                        covered_attr,
                        int(counter.get("covered", 0)),
                    )
                    setattr(
                        pkg_coverage,
                        missed_attr,
                        int(counter.get("missed", 0)),
                    )

            packages.append(pkg_coverage)

        report = CoverageReport(
            source_path=xml_path,
            report_name=report_name,
            packages=packages,
            session_id=session_id,
            timestamp=timestamp,
        )

        logger.info(
            "Parsed JaCoCo report",
            extra={
                "path": str(xml_path),
                "packages": len(packages),
                "line_coverage": f"{report.line_coverage_percent:.1f}%",
            },
        )

        return report

    def parse_aggregate(self, project_path: Path) -> CoverageReport | None:
        """Parse aggregated JaCoCo report from project.

        Searches for JaCoCo aggregate reports in standard Maven locations
        and parses the first found.

        Args:
            project_path: Path to Maven project root

        Returns:
            CoverageReport if found, None otherwise
        """
        # Standard locations for aggregate report
        search_paths = [
            project_path / "target" / "site" / "jacoco-aggregate" / "jacoco.xml",
            project_path / "target" / "site" / "jacoco" / "jacoco.xml",
            project_path / "report" / "target" / "site" / "jacoco-aggregate" / "jacoco.xml",
            project_path / "coverage-report" / "target" / "site" / "jacoco-aggregate" / "jacoco.xml",
        ]

        # Also check for reports in module targets
        for pom_path in project_path.rglob("pom.xml"):
            module_path = pom_path.parent
            search_paths.extend([
                module_path / "target" / "site" / "jacoco" / "jacoco.xml",
                module_path / "target" / "site" / "jacoco-aggregate" / "jacoco.xml",
            ])

        for report_path in search_paths:
            if report_path.exists():
                try:
                    return self.parse(report_path)
                except Exception as e:
                    logger.warning(f"Failed to parse {report_path}: {e}")
                    continue

        logger.warning(
            "No JaCoCo report found",
            extra={"project": str(project_path)},
        )
        return None


def parse_jacoco_report(path: str | Path) -> CoverageReport:
    """Convenience function to parse a JaCoCo XML report.

    Args:
        path: Path to jacoco.xml file

    Returns:
        CoverageReport with parsed data
    """
    parser = JaCoCoParser()
    return parser.parse(Path(path))


def compute_coverage_delta(
    baseline: CoverageReport,
    post_migration: CoverageReport,
) -> float:
    """Compute coverage delta between baseline and post-migration.

    Args:
        baseline: Pre-migration coverage report
        post_migration: Post-migration coverage report

    Returns:
        Coverage delta in percentage points (baseline - post_migration).
        Positive values indicate coverage loss.
    """
    delta = baseline.line_coverage_percent - post_migration.line_coverage_percent

    logger.debug(
        "Computed coverage delta",
        extra={
            "baseline_coverage": f"{baseline.line_coverage_percent:.1f}%",
            "post_migration_coverage": f"{post_migration.line_coverage_percent:.1f}%",
            "delta": f"{delta:.2f}pp",
        },
    )

    return delta


def meets_coverage_threshold(
    baseline: CoverageReport,
    post_migration: CoverageReport,
    threshold: float = 5.0,
) -> bool:
    """Check if coverage preservation threshold is met.

    Args:
        baseline: Pre-migration coverage report
        post_migration: Post-migration coverage report
        threshold: Maximum allowed coverage drop in percentage points

    Returns:
        True if coverage drop is within threshold
    """
    delta = compute_coverage_delta(baseline, post_migration)
    meets = delta <= threshold

    if not meets:
        logger.warning(
            "Coverage threshold exceeded",
            extra={
                "delta": f"{delta:.2f}pp",
                "threshold": f"{threshold}pp",
            },
        )

    return meets


__all__ = [
    "CoverageReport",
    "JaCoCoParser",
    "PackageCoverage",
    "compute_coverage_delta",
    "meets_coverage_threshold",
    "parse_jacoco_report",
]
