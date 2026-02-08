"""
Structured logging configuration for FreshBrew.

This module provides logging setup with JSON formatting for structured logs,
log rotation, and configurable console and file handlers. It supports the
evaluation pipeline's need for comprehensive logging with machine-readable
output for post-hoc analysis.

Key Features:
    - Structured JSON logging for machine parsing
    - Console output with human-readable formatting
    - File rotation to prevent disk exhaustion
    - Per-module logger instances with hierarchy

Example:
    >>> from freshbrew.utils.logging_config import setup_logging, get_logger
    >>> setup_logging(level="DEBUG", log_file="freshbrew.log")
    >>> logger = get_logger(__name__)
    >>> logger.info("Starting evaluation", extra={"model": "gemini-2.5-flash"})

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

# Root logger name for FreshBrew
ROOT_LOGGER_NAME = "freshbrew"

# Default configuration
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
DEFAULT_MAX_BYTES = 10 * 1024 * 1024  # 10 MB
DEFAULT_BACKUP_COUNT = 5


class JSONFormatter(logging.Formatter):
    """JSON log formatter for structured logging.

    Formats log records as JSON objects for machine parsing and analysis.
    Includes standard fields (timestamp, level, logger, message) plus any
    extra fields provided in the log record.

    Attributes:
        include_extra: Whether to include extra fields in output
    """

    def __init__(self, include_extra: bool = True) -> None:
        """Initialize JSON formatter.

        Args:
            include_extra: Whether to include extra fields in JSON output
        """
        super().__init__()
        self.include_extra = include_extra
        # Standard LogRecord attributes to exclude from extra
        self._standard_attrs = {
            "name",
            "msg",
            "args",
            "created",
            "filename",
            "funcName",
            "levelname",
            "levelno",
            "lineno",
            "module",
            "msecs",
            "pathname",
            "process",
            "processName",
            "relativeCreated",
            "stack_info",
            "exc_info",
            "exc_text",
            "thread",
            "threadName",
            "message",
            "asctime",
            "taskName",
        }

    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON string.

        Args:
            record: The log record to format

        Returns:
            JSON-formatted log string
        """
        # Build base log entry
        log_entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Add location info
        log_entry["location"] = {
            "file": record.filename,
            "function": record.funcName,
            "line": record.lineno,
        }

        # Add exception info if present
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)

        # Add extra fields
        if self.include_extra:
            extra_fields: dict[str, Any] = {}
            for key, value in record.__dict__.items():
                if key not in self._standard_attrs:
                    try:
                        # Ensure value is JSON-serializable
                        json.dumps(value)
                        extra_fields[key] = value
                    except (TypeError, ValueError):
                        extra_fields[key] = str(value)
            if extra_fields:
                log_entry["extra"] = extra_fields

        return json.dumps(log_entry, default=str)


class ColoredFormatter(logging.Formatter):
    """Colored console formatter for human-readable output.

    Applies ANSI color codes to log levels for better visibility
    in terminal output.
    """

    # ANSI color codes
    COLORS = {
        "DEBUG": "\033[36m",     # Cyan
        "INFO": "\033[32m",      # Green
        "WARNING": "\033[33m",   # Yellow
        "ERROR": "\033[31m",     # Red
        "CRITICAL": "\033[1;31m",  # Bold Red
    }
    RESET = "\033[0m"

    def __init__(
        self,
        fmt: str = DEFAULT_LOG_FORMAT,
        datefmt: str = DEFAULT_DATE_FORMAT,
        use_colors: bool = True,
    ) -> None:
        """Initialize colored formatter.

        Args:
            fmt: Log message format string
            datefmt: Date format string
            use_colors: Whether to apply ANSI colors
        """
        super().__init__(fmt=fmt, datefmt=datefmt)
        self.use_colors = use_colors and sys.stderr.isatty()

    def format(self, record: logging.LogRecord) -> str:
        """Format log record with optional colors.

        Args:
            record: The log record to format

        Returns:
            Formatted log string with optional ANSI colors
        """
        if self.use_colors and record.levelname in self.COLORS:
            # Colorize the level name
            original_levelname = record.levelname
            record.levelname = (
                f"{self.COLORS[record.levelname]}"
                f"{record.levelname}"
                f"{self.RESET}"
            )
            result = super().format(record)
            record.levelname = original_levelname
            return result
        return super().format(record)


def setup_logging(
    level: str = DEFAULT_LOG_LEVEL,
    log_file: str | Path | None = None,
    json_format: bool = True,
    use_colors: bool = True,
    max_bytes: int = DEFAULT_MAX_BYTES,
    backup_count: int = DEFAULT_BACKUP_COUNT,
) -> logging.Logger:
    """Set up logging configuration for FreshBrew.

    Configures the root FreshBrew logger with console output and optional
    file output. Console uses colored formatting for readability while
    file output uses JSON for machine parsing.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Path to log file. If None, only console logging is enabled.
        json_format: Whether to use JSON formatting for file output
        use_colors: Whether to use ANSI colors in console output
        max_bytes: Maximum log file size before rotation
        backup_count: Number of rotated log files to keep

    Returns:
        Configured root logger for FreshBrew

    Example:
        >>> logger = setup_logging(level="DEBUG", log_file="logs/freshbrew.log")
        >>> logger.info("Evaluation started")
    """
    # Get or create root logger
    root_logger = logging.getLogger(ROOT_LOGGER_NAME)
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Clear existing handlers
    root_logger.handlers.clear()

    # Console handler with colored output
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(logging.DEBUG)
    console_formatter = ColoredFormatter(use_colors=use_colors)
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)

    # File handler with JSON or text output
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)

        if json_format:
            file_formatter = JSONFormatter()
        else:
            file_formatter = logging.Formatter(
                fmt=DEFAULT_LOG_FORMAT,
                datefmt=DEFAULT_DATE_FORMAT,
            )
        file_handler.setFormatter(file_formatter)
        root_logger.addHandler(file_handler)

    # Prevent propagation to root logger
    root_logger.propagate = False

    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance for a specific module.

    Creates a child logger under the FreshBrew logging hierarchy.
    If the module name starts with "freshbrew.", it is used directly;
    otherwise, it is prefixed with "freshbrew.".

    Args:
        name: Module or component name (typically __name__)

    Returns:
        Logger instance for the specified name

    Example:
        >>> logger = get_logger(__name__)
        >>> logger.debug("Processing repository", extra={"repo": "example/repo"})
    """
    if name.startswith(ROOT_LOGGER_NAME):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")


def log_exception(
    logger: logging.Logger,
    message: str,
    exc: BaseException,
    level: int = logging.ERROR,
    **extra: Any,
) -> None:
    """Log an exception with context.

    Convenience function for logging exceptions with additional
    context information in the extra fields.

    Args:
        logger: Logger instance to use
        message: Error message describing the context
        exc: The exception to log
        level: Logging level (default: ERROR)
        **extra: Additional context fields to include
    """
    extra["exception_type"] = type(exc).__name__
    extra["exception_message"] = str(exc)
    logger.log(level, message, exc_info=exc, extra=extra)


__all__ = [
    "ColoredFormatter",
    "JSONFormatter",
    "get_logger",
    "log_exception",
    "setup_logging",
]
