"""
Utility modules for FreshBrew.

This package provides shared utilities used across the FreshBrew benchmark
system including logging configuration, database management, and validation.

Modules:
    logging_config: Structured logging setup with rotation and formatting
    db: SQLite database manager for result storage
    validation: Input validation helpers

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from freshbrew.utils.db import DatabaseManager, get_database
from freshbrew.utils.logging_config import get_logger, setup_logging
from freshbrew.utils.validation import (
    validate_path,
    validate_url,
)

__all__ = [
    "DatabaseManager",
    "get_database",
    "get_logger",
    "setup_logging",
    "validate_path",
    "validate_url",
]
