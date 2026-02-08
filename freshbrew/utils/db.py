"""
SQLite database manager for FreshBrew.

This module provides database utilities for storing and querying benchmark
results, curation metadata, and evaluation metrics. It implements a
thread-safe connection manager with schema versioning support.

Key Features:
    - Thread-safe connection pooling
    - Schema versioning and migration
    - Result storage and retrieval
    - Metrics aggregation queries

Example:
    >>> from freshbrew.utils.db import get_database
    >>> db = get_database("results.sqlite")
    >>> db.insert_result(run_id, repository, model, success=True)
    >>> results = db.get_results_by_model("gemini-2.5-flash")

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from freshbrew.utils.logging_config import get_logger

logger = get_logger(__name__)

# Current schema version
SCHEMA_VERSION = 1

# Database schema SQL
SCHEMA_SQL = """
-- Schema version tracking
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

-- Evaluation runs table
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    model TEXT NOT NULL,
    target_jdk INTEGER NOT NULL,
    config_hash TEXT,
    status TEXT DEFAULT 'running',
    total_repositories INTEGER DEFAULT 0,
    successful_migrations INTEGER DEFAULT 0,
    failed_migrations INTEGER DEFAULT 0
);

-- Repository metadata table
CREATE TABLE IF NOT EXISTS repositories (
    repo_id TEXT PRIMARY KEY,
    url TEXT NOT NULL,
    owner TEXT NOT NULL,
    name TEXT NOT NULL,
    stars INTEGER,
    forks INTEGER,
    commit_sha TEXT,
    last_commit_date TEXT,
    license_spdx TEXT,
    lines_of_code INTEGER,
    java_files INTEGER,
    external_dependencies INTEGER,
    maven_modules INTEGER,
    baseline_coverage REAL,
    jdk8_build_status TEXT,
    jdk17_build_status TEXT,
    created_at TEXT NOT NULL
);

-- Evaluation results table
CREATE TABLE IF NOT EXISTS results (
    result_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    repo_id TEXT NOT NULL,
    model TEXT NOT NULL,
    target_jdk INTEGER NOT NULL,
    
    -- Three-gate results
    compilation_success INTEGER,
    test_success INTEGER,
    coverage_preserved INTEGER,
    overall_success INTEGER,
    
    -- Coverage metrics
    baseline_coverage REAL,
    post_migration_coverage REAL,
    coverage_delta REAL,
    
    -- Efficiency metrics
    steps_count INTEGER,
    input_tokens INTEGER,
    output_tokens INTEGER,
    total_tokens INTEGER,
    cost_usd REAL,
    duration_seconds REAL,
    build_duration_seconds REAL,
    
    -- Failure information
    failure_gate TEXT,
    failure_category TEXT,
    failure_message TEXT,
    
    -- Timestamps
    started_at TEXT NOT NULL,
    completed_at TEXT,
    
    FOREIGN KEY (run_id) REFERENCES runs(run_id),
    FOREIGN KEY (repo_id) REFERENCES repositories(repo_id)
);

-- Agent traces table (optional detailed logging)
CREATE TABLE IF NOT EXISTS agent_traces (
    trace_id INTEGER PRIMARY KEY AUTOINCREMENT,
    result_id INTEGER NOT NULL,
    step_number INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT,
    tool_name TEXT,
    tool_input TEXT,
    tool_output TEXT,
    tokens_used INTEGER,
    timestamp TEXT NOT NULL,
    
    FOREIGN KEY (result_id) REFERENCES results(result_id)
);

-- Build logs table
CREATE TABLE IF NOT EXISTS build_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    result_id INTEGER NOT NULL,
    build_phase TEXT NOT NULL,
    jdk_version INTEGER NOT NULL,
    exit_code INTEGER,
    stdout TEXT,
    stderr TEXT,
    duration_seconds REAL,
    timestamp TEXT NOT NULL,
    
    FOREIGN KEY (result_id) REFERENCES results(result_id)
);

-- API cache table for GitHub requests
CREATE TABLE IF NOT EXISTS api_cache (
    cache_key TEXT PRIMARY KEY,
    response_data TEXT NOT NULL,
    cached_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

-- Indexes for common queries
CREATE INDEX IF NOT EXISTS idx_results_run ON results(run_id);
CREATE INDEX IF NOT EXISTS idx_results_repo ON results(repo_id);
CREATE INDEX IF NOT EXISTS idx_results_model ON results(model);
CREATE INDEX IF NOT EXISTS idx_results_success ON results(overall_success);
CREATE INDEX IF NOT EXISTS idx_repos_stars ON repositories(stars DESC);
CREATE INDEX IF NOT EXISTS idx_cache_expires ON api_cache(expires_at);
"""


@dataclass
class EvaluationResult:
    """Data class for evaluation result records.

    Attributes:
        run_id: Unique identifier for the evaluation run
        repo_id: Repository identifier
        model: Model name used for migration
        target_jdk: Target JDK version (17 or 21)
        compilation_success: Whether compilation succeeded
        test_success: Whether all tests passed
        coverage_preserved: Whether coverage threshold was maintained
        overall_success: Combined success indicator
        baseline_coverage: Pre-migration test coverage percentage
        post_migration_coverage: Post-migration test coverage percentage
        coverage_delta: Change in coverage (baseline - post)
        steps_count: Number of agent steps taken
        input_tokens: Total input tokens consumed
        output_tokens: Total output tokens generated
        cost_usd: Total cost in USD
        duration_seconds: Total evaluation time
        failure_gate: Gate where failure occurred (if any)
        failure_category: Classified failure type
        failure_message: Detailed failure description
    """

    run_id: str
    repo_id: str
    model: str
    target_jdk: int
    compilation_success: bool | None = None
    test_success: bool | None = None
    coverage_preserved: bool | None = None
    overall_success: bool = False
    baseline_coverage: float | None = None
    post_migration_coverage: float | None = None
    coverage_delta: float | None = None
    steps_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    duration_seconds: float = 0.0
    build_duration_seconds: float = 0.0
    failure_gate: str | None = None
    failure_category: str | None = None
    failure_message: str | None = None
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = None


class DatabaseManager:
    """Thread-safe SQLite database manager for FreshBrew.

    Provides connection management, schema initialization, and
    CRUD operations for benchmark data storage.

    Attributes:
        db_path: Path to the SQLite database file
    """

    def __init__(self, db_path: str | Path) -> None:
        """Initialize database manager.

        Args:
            db_path: Path to the SQLite database file
        """
        self.db_path = Path(db_path)
        self._local = threading.local()
        self._lock = threading.Lock()
        self._initialized = False

        # Ensure parent directory exists
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Initialize schema
        self._initialize_schema()

    def _get_connection(self) -> sqlite3.Connection:
        """Get thread-local database connection.

        Returns:
            SQLite connection for the current thread
        """
        if not hasattr(self._local, "connection") or self._local.connection is None:
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            self._local.connection = conn
        return self._local.connection

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Context manager for database transactions.

        Yields:
            Database connection with automatic commit/rollback

        Example:
            >>> with db.transaction() as conn:
            ...     conn.execute("INSERT INTO ...")
        """
        conn = self._get_connection()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def _initialize_schema(self) -> None:
        """Initialize database schema if needed."""
        with self._lock:
            if self._initialized:
                return

            with self.transaction() as conn:
                # Check current schema version
                cursor = conn.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type='table' AND name='schema_version'"
                )
                if cursor.fetchone() is None:
                    # Fresh database, create schema
                    conn.executescript(SCHEMA_SQL)
                    conn.execute(
                        "INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
                        (SCHEMA_VERSION, datetime.now(timezone.utc).isoformat()),
                    )
                    logger.info(
                        "Initialized database schema",
                        extra={"version": SCHEMA_VERSION, "path": str(self.db_path)},
                    )

            self._initialized = True

    def insert_result(self, result: EvaluationResult) -> int:
        """Insert an evaluation result record.

        Args:
            result: EvaluationResult instance to store

        Returns:
            The inserted row ID
        """
        sql = """
            INSERT INTO results (
                run_id, repo_id, model, target_jdk,
                compilation_success, test_success, coverage_preserved, overall_success,
                baseline_coverage, post_migration_coverage, coverage_delta,
                steps_count, input_tokens, output_tokens, total_tokens, cost_usd,
                duration_seconds, build_duration_seconds,
                failure_gate, failure_category, failure_message,
                started_at, completed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        total_tokens = result.input_tokens + result.output_tokens
        completed_at = result.completed_at.isoformat() if result.completed_at else None

        with self.transaction() as conn:
            cursor = conn.execute(
                sql,
                (
                    result.run_id,
                    result.repo_id,
                    result.model,
                    result.target_jdk,
                    int(result.compilation_success) if result.compilation_success is not None else None,
                    int(result.test_success) if result.test_success is not None else None,
                    int(result.coverage_preserved) if result.coverage_preserved is not None else None,
                    int(result.overall_success),
                    result.baseline_coverage,
                    result.post_migration_coverage,
                    result.coverage_delta,
                    result.steps_count,
                    result.input_tokens,
                    result.output_tokens,
                    total_tokens,
                    result.cost_usd,
                    result.duration_seconds,
                    result.build_duration_seconds,
                    result.failure_gate,
                    result.failure_category,
                    result.failure_message,
                    result.started_at.isoformat(),
                    completed_at,
                ),
            )
            return cursor.lastrowid or 0

    def get_results_by_run(self, run_id: str) -> list[dict[str, Any]]:
        """Retrieve all results for a specific run.

        Args:
            run_id: The evaluation run identifier

        Returns:
            List of result dictionaries
        """
        conn = self._get_connection()
        cursor = conn.execute(
            "SELECT * FROM results WHERE run_id = ? ORDER BY result_id",
            (run_id,),
        )
        return [dict(row) for row in cursor.fetchall()]

    def get_results_by_model(self, model: str) -> list[dict[str, Any]]:
        """Retrieve all results for a specific model.

        Args:
            model: Model name to filter by

        Returns:
            List of result dictionaries
        """
        conn = self._get_connection()
        cursor = conn.execute(
            "SELECT * FROM results WHERE model = ? ORDER BY started_at DESC",
            (model,),
        )
        return [dict(row) for row in cursor.fetchall()]

    def get_success_rates(self) -> list[dict[str, Any]]:
        """Compute success rates by model and target JDK.

        Returns:
            List of dictionaries with model, target_jdk, and success rates
        """
        sql = """
            SELECT 
                model,
                target_jdk,
                COUNT(*) as total,
                SUM(compilation_success) as compilation_successes,
                SUM(test_success) as test_successes,
                SUM(coverage_preserved) as coverage_successes,
                SUM(overall_success) as overall_successes,
                ROUND(AVG(overall_success) * 100, 2) as success_rate,
                ROUND(AVG(steps_count), 1) as avg_steps,
                ROUND(AVG(cost_usd), 4) as avg_cost
            FROM results
            GROUP BY model, target_jdk
            ORDER BY model, target_jdk
        """
        conn = self._get_connection()
        cursor = conn.execute(sql)
        return [dict(row) for row in cursor.fetchall()]

    def cache_get(self, key: str) -> str | None:
        """Retrieve cached API response.

        Args:
            key: Cache key

        Returns:
            Cached response data if valid, None otherwise
        """
        conn = self._get_connection()
        cursor = conn.execute(
            "SELECT response_data FROM api_cache "
            "WHERE cache_key = ? AND expires_at > ?",
            (key, datetime.now(timezone.utc).isoformat()),
        )
        row = cursor.fetchone()
        return row["response_data"] if row else None

    def cache_set(self, key: str, data: str, ttl_seconds: int = 86400) -> None:
        """Store API response in cache.

        Args:
            key: Cache key
            data: Response data to cache
            ttl_seconds: Time-to-live in seconds (default: 24 hours)
        """
        now = datetime.now(timezone.utc)
        expires = datetime.fromtimestamp(now.timestamp() + ttl_seconds, tz=timezone.utc)

        with self.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO api_cache (cache_key, response_data, cached_at, expires_at)
                VALUES (?, ?, ?, ?)
                """,
                (key, data, now.isoformat(), expires.isoformat()),
            )

    def close(self) -> None:
        """Close database connection for current thread."""
        if hasattr(self._local, "connection") and self._local.connection:
            self._local.connection.close()
            self._local.connection = None


# Global database instance
_db_instance: DatabaseManager | None = None
_db_lock = threading.Lock()


def get_database(db_path: str | Path | None = None) -> DatabaseManager:
    """Get or create the global database manager instance.

    Args:
        db_path: Path to database file. Only used on first call.

    Returns:
        DatabaseManager instance
    """
    global _db_instance

    with _db_lock:
        if _db_instance is None:
            if db_path is None:
                db_path = Path("data") / "results.sqlite"
            _db_instance = DatabaseManager(db_path)
        return _db_instance


__all__ = [
    "DatabaseManager",
    "EvaluationResult",
    "get_database",
]
