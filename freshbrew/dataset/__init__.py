"""
Dataset curation module for FreshBrew.

This module provides the complete dataset curation pipeline for creating
the FreshBrew benchmark dataset. It implements the seven-stage filtering
methodology from the paper to curate Java repositories suitable for
JDK migration evaluation.

Pipeline Stages:
    1. Repository Discovery: Query GitHub for Java/Maven projects
    2. Maven Build Validation: Verify valid pom.xml structure
    3. Repository Checkout: Checkout to head or specific commit
    4. JDK 8 Build Verification: Confirm builds on JDK 8
    5. JDK 17 Failure Verification: Confirm migration is needed
    6. Test Coverage Analysis: Apply coverage threshold
    7. License Validation: Ensure permissive licensing

Example:
    >>> from freshbrew.dataset import DatasetCurator
    >>> curator = DatasetCurator(config)
    >>> dataset = curator.curate()
    >>> curator.save_dataset("dataset.jsonl")

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from freshbrew.dataset.coverage import (
    CoverageReport,
    JaCoCoParser,
    parse_jacoco_report,
)
from freshbrew.dataset.curator import DatasetCurator, RepositoryEntry
from freshbrew.dataset.github_api import GitHubClient
from freshbrew.dataset.license_check import LicenseChecker, LicenseInfo
from freshbrew.dataset.maven_utils import MavenBuildResult, MavenRunner
from freshbrew.dataset.metadata import MetadataExtractor, RepositoryMetadata

__all__ = [
    "CoverageReport",
    "DatasetCurator",
    "GitHubClient",
    "JaCoCoParser",
    "LicenseChecker",
    "LicenseInfo",
    "MavenBuildResult",
    "MavenRunner",
    "MetadataExtractor",
    "RepositoryEntry",
    "RepositoryMetadata",
    "parse_jacoco_report",
]
