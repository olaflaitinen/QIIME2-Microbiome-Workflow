"""
License validation for FreshBrew dataset curation.

This module provides utilities for detecting and validating open source
licenses in repositories. It supports the dataset curation pipeline's
requirement to include only repositories with permissive licenses.

Key Features:
    - LICENSE file detection
    - SPDX identifier parsing
    - Permissive license whitelist validation
    - License text hashing for verification

Example:
    >>> from freshbrew.dataset.license_check import LicenseChecker
    >>> checker = LicenseChecker()
    >>> info = checker.check_license(repo_path)
    >>> print(info.spdx_id, info.is_permissive)

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from freshbrew.utils.logging_config import get_logger
from freshbrew.utils.validation import validate_path

logger = get_logger(__name__)


# Default permissive license whitelist
DEFAULT_PERMISSIVE_LICENSES = frozenset([
    "Apache-2.0",
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "CC0-1.0",
    "ISC",
    "Unlicense",
    "0BSD",
    "LGPL-2.1-only",
    "LGPL-2.1-or-later",
    "LGPL-3.0-only",
    "LGPL-3.0-or-later",
    "MPL-2.0",
    "WTFPL",
    "Zlib",
    "BSL-1.0",
    "PostgreSQL",
])

# Common license file names
LICENSE_FILE_NAMES = [
    "LICENSE",
    "LICENSE.txt",
    "LICENSE.md",
    "LICENSE.rst",
    "LICENCE",
    "LICENCE.txt",
    "LICENCE.md",
    "COPYING",
    "COPYING.txt",
    "COPYING.md",
]


@dataclass
class LicenseInfo:
    """Information about a repository's license.

    Attributes:
        spdx_id: SPDX license identifier (e.g., "MIT", "Apache-2.0")
        file_path: Path to the license file
        file_hash: SHA256 hash of license file content
        is_permissive: Whether license is in permissive whitelist
        confidence: Detection confidence (0.0-1.0)
        source: How the license was detected ("file", "github_api", "pom.xml")
    """

    spdx_id: str | None = None
    file_path: Path | None = None
    file_hash: str | None = None
    is_permissive: bool = False
    confidence: float = 0.0
    source: str = "unknown"


class LicenseChecker:
    """License detection and validation for repositories.

    Detects licenses from LICENSE files, GitHub API metadata, and
    Maven POM files, then validates against a permissive license
    whitelist.

    Attributes:
        whitelist: Set of allowed SPDX license identifiers
    """

    # Patterns for detecting licenses in file content
    LICENSE_PATTERNS = {
        "Apache-2.0": [
            re.compile(r"Apache License.*Version 2\.0", re.IGNORECASE),
            re.compile(r"Licensed under the Apache License", re.IGNORECASE),
        ],
        "MIT": [
            re.compile(r"MIT License", re.IGNORECASE),
            re.compile(r"Permission is hereby granted, free of charge", re.IGNORECASE),
        ],
        "BSD-3-Clause": [
            re.compile(r"BSD 3-Clause License", re.IGNORECASE),
            re.compile(
                r"Redistributions? of source code must retain.*copyright notice",
                re.IGNORECASE | re.DOTALL,
            ),
        ],
        "BSD-2-Clause": [
            re.compile(r"BSD 2-Clause License", re.IGNORECASE),
        ],
        "GPL-2.0-only": [
            re.compile(r"GNU General Public License.*Version 2", re.IGNORECASE),
        ],
        "GPL-3.0-only": [
            re.compile(r"GNU General Public License.*Version 3", re.IGNORECASE),
        ],
        "LGPL-2.1-only": [
            re.compile(r"GNU Lesser General Public License.*Version 2\.1", re.IGNORECASE),
        ],
        "LGPL-3.0-only": [
            re.compile(r"GNU Lesser General Public License.*Version 3", re.IGNORECASE),
        ],
        "MPL-2.0": [
            re.compile(r"Mozilla Public License.*Version 2\.0", re.IGNORECASE),
        ],
        "CC0-1.0": [
            re.compile(r"CC0 1\.0 Universal", re.IGNORECASE),
            re.compile(r"Creative Commons Zero", re.IGNORECASE),
        ],
        "ISC": [
            re.compile(r"ISC License", re.IGNORECASE),
        ],
        "Unlicense": [
            re.compile(r"This is free and unencumbered software", re.IGNORECASE),
        ],
    }

    def __init__(
        self,
        whitelist: set[str] | frozenset[str] | None = None,
    ) -> None:
        """Initialize license checker.

        Args:
            whitelist: Set of allowed SPDX identifiers.
                Defaults to DEFAULT_PERMISSIVE_LICENSES.
        """
        self.whitelist = frozenset(whitelist) if whitelist else DEFAULT_PERMISSIVE_LICENSES

        logger.debug(
            "Initialized LicenseChecker",
            extra={"whitelist_size": len(self.whitelist)},
        )

    def _find_license_file(self, repo_path: Path) -> Path | None:
        """Find license file in repository.

        Args:
            repo_path: Path to repository root

        Returns:
            Path to license file if found, None otherwise
        """
        for name in LICENSE_FILE_NAMES:
            license_path = repo_path / name
            if license_path.is_file():
                return license_path

        return None

    def _hash_file(self, file_path: Path) -> str:
        """Compute SHA256 hash of file content.

        Args:
            file_path: Path to file

        Returns:
            Hex-encoded SHA256 hash
        """
        hasher = hashlib.sha256()
        with file_path.open("rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def _detect_from_content(self, content: str) -> tuple[str | None, float]:
        """Detect license from file content.

        Args:
            content: License file content

        Returns:
            Tuple of (SPDX identifier, confidence)
        """
        for spdx_id, patterns in self.LICENSE_PATTERNS.items():
            for pattern in patterns:
                if pattern.search(content):
                    return spdx_id, 0.9

        return None, 0.0

    def _detect_from_pom(self, repo_path: Path) -> tuple[str | None, float]:
        """Detect license from Maven POM file.

        Args:
            repo_path: Path to repository root

        Returns:
            Tuple of (SPDX identifier, confidence)
        """
        pom_path = repo_path / "pom.xml"
        if not pom_path.exists():
            return None, 0.0

        try:
            from defusedxml import ElementTree as DefusedET

            tree = DefusedET.parse(str(pom_path))
            root = tree.getroot()

            # Handle namespace
            ns = {"m": "http://maven.apache.org/POM/4.0.0"}
            ns_prefix = "{http://maven.apache.org/POM/4.0.0}"

            # Find license elements
            licenses = root.findall(f"{ns_prefix}licenses/{ns_prefix}license")
            if not licenses:
                licenses = root.findall("licenses/license")

            if licenses:
                license_elem = licenses[0]
                name_elem = license_elem.find(f"{ns_prefix}name") or license_elem.find("name")
                url_elem = license_elem.find(f"{ns_prefix}url") or license_elem.find("url")

                if name_elem is not None and name_elem.text:
                    name = name_elem.text.strip()

                    # Try to map to SPDX
                    name_lower = name.lower()
                    if "apache" in name_lower and "2.0" in name_lower:
                        return "Apache-2.0", 0.8
                    if "mit" in name_lower:
                        return "MIT", 0.8
                    if "bsd" in name_lower:
                        if "3" in name_lower:
                            return "BSD-3-Clause", 0.7
                        if "2" in name_lower:
                            return "BSD-2-Clause", 0.7
                    if "lgpl" in name_lower:
                        if "3" in name_lower:
                            return "LGPL-3.0-only", 0.7
                        if "2.1" in name_lower:
                            return "LGPL-2.1-only", 0.7
                    if "gpl" in name_lower:
                        if "3" in name_lower:
                            return "GPL-3.0-only", 0.7
                        if "2" in name_lower:
                            return "GPL-2.0-only", 0.7

        except Exception as e:
            logger.debug(f"Failed to parse POM for license: {e}")

        return None, 0.0

    def check_license(self, repo_path: str | Path) -> LicenseInfo:
        """Check license for a repository.

        Attempts to detect the license from LICENSE files, then falls
        back to POM.xml parsing if no license file is found.

        Args:
            repo_path: Path to repository root

        Returns:
            LicenseInfo with detection results
        """
        repo_path = validate_path(repo_path, must_exist=True, must_be_dir=True)

        # Try LICENSE file first
        license_file = self._find_license_file(repo_path)
        if license_file:
            try:
                content = license_file.read_text(encoding="utf-8", errors="replace")
                file_hash = self._hash_file(license_file)
                spdx_id, confidence = self._detect_from_content(content)

                info = LicenseInfo(
                    spdx_id=spdx_id,
                    file_path=license_file,
                    file_hash=file_hash,
                    is_permissive=spdx_id in self.whitelist if spdx_id else False,
                    confidence=confidence,
                    source="file",
                )

                logger.debug(
                    "License detected from file",
                    extra={
                        "repo": str(repo_path),
                        "spdx_id": spdx_id,
                        "confidence": confidence,
                    },
                )

                return info

            except Exception as e:
                logger.warning(f"Failed to read license file: {e}")

        # Fall back to POM.xml
        spdx_id, confidence = self._detect_from_pom(repo_path)
        if spdx_id:
            return LicenseInfo(
                spdx_id=spdx_id,
                is_permissive=spdx_id in self.whitelist,
                confidence=confidence,
                source="pom.xml",
            )

        # No license found
        logger.debug(
            "No license detected",
            extra={"repo": str(repo_path)},
        )

        return LicenseInfo(
            spdx_id=None,
            is_permissive=False,
            confidence=0.0,
            source="none",
        )

    def is_permissive(self, license_info: LicenseInfo) -> bool:
        """Check if license is permissive.

        Args:
            license_info: License information to check

        Returns:
            True if license is in whitelist
        """
        return license_info.spdx_id in self.whitelist if license_info.spdx_id else False


__all__ = [
    "DEFAULT_PERMISSIVE_LICENSES",
    "LicenseChecker",
    "LicenseInfo",
]
