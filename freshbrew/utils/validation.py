"""
Input validation utilities for FreshBrew.

This module provides validation functions for paths, URLs, configuration
values, and other inputs used throughout the benchmark system. It implements
defensive validation to prevent common errors and security issues.

Key Features:
    - Path validation with traversal protection
    - URL validation for GitHub and API endpoints
    - Configuration schema validation
    - Type-safe validation with clear error messages

Example:
    >>> from freshbrew.utils.validation import validate_path, validate_url
    >>> repo_path = validate_path("/path/to/repo", must_exist=True)
    >>> github_url = validate_url("https://github.com/owner/repo")

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from freshbrew.utils.logging_config import get_logger

logger = get_logger(__name__)


class ValidationError(Exception):
    """Exception raised for validation failures.

    Attributes:
        field: Name of the field that failed validation
        value: The invalid value
        message: Description of the validation failure
    """

    def __init__(self, field: str, value: Any, message: str) -> None:
        """Initialize validation error.

        Args:
            field: Name of the invalid field
            value: The value that failed validation
            message: Explanation of why validation failed
        """
        self.field = field
        self.value = value
        self.message = message
        super().__init__(f"Validation failed for '{field}': {message}")


def validate_path(
    path: str | Path,
    must_exist: bool = False,
    must_be_file: bool = False,
    must_be_dir: bool = False,
    allow_relative: bool = True,
    base_dir: Path | None = None,
) -> Path:
    """Validate and normalize a filesystem path.

    Performs validation checks on the path including existence,
    type verification, and path traversal prevention.

    Args:
        path: Path string or Path object to validate
        must_exist: If True, path must exist on filesystem
        must_be_file: If True, path must be a file
        must_be_dir: If True, path must be a directory
        allow_relative: If True, relative paths are allowed
        base_dir: Base directory for resolving relative paths

    Returns:
        Validated and normalized Path object

    Raises:
        ValidationError: If validation fails

    Example:
        >>> path = validate_path("./data/repos", must_be_dir=True)
        >>> path = validate_path("/etc/passwd", must_exist=True, must_be_file=True)
    """
    # Convert to Path if needed
    if isinstance(path, str):
        path = Path(path)

    # Handle relative paths
    if not path.is_absolute():
        if not allow_relative:
            raise ValidationError(
                "path",
                str(path),
                "Relative paths are not allowed",
            )
        if base_dir is not None:
            path = base_dir / path
        else:
            path = path.resolve()
    else:
        path = path.resolve()

    # Path traversal check
    if base_dir is not None:
        resolved_base = base_dir.resolve()
        try:
            path.relative_to(resolved_base)
        except ValueError as exc:
            raise ValidationError(
                "path",
                str(path),
                f"Path traversal detected: path escapes base directory '{resolved_base}'",
            ) from exc

    # Existence check
    if must_exist and not path.exists():
        raise ValidationError(
            "path",
            str(path),
            "Path does not exist",
        )

    # Type checks
    if must_be_file:
        if path.exists() and not path.is_file():
            raise ValidationError(
                "path",
                str(path),
                "Path exists but is not a file",
            )
    elif must_be_dir:
        if path.exists() and not path.is_dir():
            raise ValidationError(
                "path",
                str(path),
                "Path exists but is not a directory",
            )

    return path


def validate_url(
    url: str,
    allowed_schemes: tuple[str, ...] = ("http", "https"),
    require_host: bool = True,
    allowed_hosts: tuple[str, ...] | None = None,
) -> str:
    """Validate a URL string.

    Parses and validates the URL, checking scheme, host, and other
    components for correctness.

    Args:
        url: URL string to validate
        allowed_schemes: Tuple of allowed URL schemes
        require_host: If True, URL must include a hostname
        allowed_hosts: If provided, hostname must be in this list

    Returns:
        The validated URL string (normalized)

    Raises:
        ValidationError: If validation fails

    Example:
        >>> url = validate_url("https://github.com/owner/repo")
        >>> github_url = validate_url(url, allowed_hosts=("github.com",))
    """
    if not url or not isinstance(url, str):
        raise ValidationError("url", url, "URL must be a non-empty string")

    try:
        parsed = urlparse(url)
    except Exception as exc:
        raise ValidationError("url", url, f"Failed to parse URL: {exc}") from exc

    # Check scheme
    if not parsed.scheme:
        raise ValidationError("url", url, "URL must include a scheme (e.g., https://)")

    if parsed.scheme.lower() not in allowed_schemes:
        raise ValidationError(
            "url",
            url,
            f"URL scheme '{parsed.scheme}' not allowed. Allowed: {allowed_schemes}",
        )

    # Check host
    if require_host and not parsed.netloc:
        raise ValidationError("url", url, "URL must include a hostname")

    if allowed_hosts is not None:
        hostname = parsed.hostname or ""
        if hostname.lower() not in [h.lower() for h in allowed_hosts]:
            raise ValidationError(
                "url",
                url,
                f"Hostname '{hostname}' not in allowed list: {allowed_hosts}",
            )

    return url


def validate_github_url(url: str) -> tuple[str, str]:
    """Validate a GitHub repository URL and extract owner/repo.

    Args:
        url: GitHub repository URL

    Returns:
        Tuple of (owner, repo_name)

    Raises:
        ValidationError: If URL is not a valid GitHub repository URL

    Example:
        >>> owner, repo = validate_github_url("https://github.com/google/guava")
        >>> print(owner, repo)
        google guava
    """
    validated = validate_url(url, allowed_hosts=("github.com", "www.github.com"))

    # Parse path to extract owner and repo
    parsed = urlparse(validated)
    path_parts = [p for p in parsed.path.split("/") if p]

    if len(path_parts) < 2:
        raise ValidationError(
            "github_url",
            url,
            "GitHub URL must be in format: https://github.com/owner/repo",
        )

    owner = path_parts[0]
    repo = path_parts[1]

    # Remove .git suffix if present
    if repo.endswith(".git"):
        repo = repo[:-4]

    # Validate owner and repo names
    name_pattern = re.compile(r"^[a-zA-Z0-9]([a-zA-Z0-9._-]*[a-zA-Z0-9])?$")

    if not name_pattern.match(owner):
        raise ValidationError(
            "github_owner",
            owner,
            "Invalid GitHub owner name format",
        )

    if not name_pattern.match(repo):
        raise ValidationError(
            "github_repo",
            repo,
            "Invalid GitHub repository name format",
        )

    return owner, repo


def validate_jdk_version(version: int) -> int:
    """Validate a JDK version number.

    Args:
        version: JDK version number (e.g., 8, 17, 21)

    Returns:
        The validated version number

    Raises:
        ValidationError: If version is not supported

    Example:
        >>> version = validate_jdk_version(17)
    """
    supported_versions = {8, 11, 17, 21}

    if not isinstance(version, int):
        raise ValidationError(
            "jdk_version",
            version,
            f"JDK version must be an integer, got {type(version).__name__}",
        )

    if version not in supported_versions:
        raise ValidationError(
            "jdk_version",
            version,
            f"JDK version {version} not supported. Supported: {sorted(supported_versions)}",
        )

    return version


def validate_coverage_threshold(threshold: float) -> float:
    """Validate a coverage threshold value.

    Args:
        threshold: Coverage threshold in percentage points

    Returns:
        The validated threshold value

    Raises:
        ValidationError: If threshold is out of valid range
    """
    if not isinstance(threshold, (int, float)):
        raise ValidationError(
            "coverage_threshold",
            threshold,
            f"Threshold must be a number, got {type(threshold).__name__}",
        )

    if threshold < 0 or threshold > 100:
        raise ValidationError(
            "coverage_threshold",
            threshold,
            "Threshold must be between 0 and 100 percentage points",
        )

    return float(threshold)


def validate_model_name(name: str, available_models: set[str] | None = None) -> str:
    """Validate a model name.

    Args:
        name: Model name to validate
        available_models: Set of valid model names. If None, only format is checked.

    Returns:
        The validated model name

    Raises:
        ValidationError: If model name is invalid
    """
    if not name or not isinstance(name, str):
        raise ValidationError(
            "model_name",
            name,
            "Model name must be a non-empty string",
        )

    # Basic format check
    if not re.match(r"^[a-zA-Z0-9][\w.-]*$", name):
        raise ValidationError(
            "model_name",
            name,
            "Model name contains invalid characters",
        )

    # Check against available models if provided
    if available_models is not None and name not in available_models:
        raise ValidationError(
            "model_name",
            name,
            f"Unknown model. Available: {sorted(available_models)}",
        )

    return name


def validate_positive_int(
    value: Any,
    field_name: str,
    min_value: int = 1,
    max_value: int | None = None,
) -> int:
    """Validate a positive integer value.

    Args:
        value: Value to validate
        field_name: Name of the field for error messages
        min_value: Minimum allowed value (default: 1)
        max_value: Maximum allowed value (optional)

    Returns:
        The validated integer value

    Raises:
        ValidationError: If value is not a valid positive integer
    """
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValidationError(
            field_name,
            value,
            f"Must be an integer, got {type(value).__name__}",
        )

    if value < min_value:
        raise ValidationError(
            field_name,
            value,
            f"Must be at least {min_value}",
        )

    if max_value is not None and value > max_value:
        raise ValidationError(
            field_name,
            value,
            f"Must be at most {max_value}",
        )

    return value


__all__ = [
    "ValidationError",
    "validate_coverage_threshold",
    "validate_github_url",
    "validate_jdk_version",
    "validate_model_name",
    "validate_path",
    "validate_positive_int",
    "validate_url",
]
