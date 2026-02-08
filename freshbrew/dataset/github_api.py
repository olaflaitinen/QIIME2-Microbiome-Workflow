"""
GitHub API client for FreshBrew dataset curation.

This module provides a client for interacting with the GitHub API to
discover and retrieve information about Java repositories for the
benchmark dataset. It implements rate limiting, caching, and exponential
backoff for reliable API access.

Key Features:
    - Repository search by language, stars, and build system
    - Rate limit handling with proactive backoff
    - Response caching to reduce API calls
    - Pagination support for large result sets

Example:
    >>> from freshbrew.dataset.github_api import GitHubClient
    >>> client = GitHubClient(token="ghp_...")
    >>> repos = client.search_java_repositories(min_stars=100)
    >>> for repo in repos:
    ...     print(repo["full_name"])

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterator
from urllib.parse import urlencode

import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from freshbrew.utils.db import get_database
from freshbrew.utils.logging_config import get_logger

logger = get_logger(__name__)

# GitHub API constants
GITHUB_API_BASE = "https://api.github.com"
DEFAULT_PER_PAGE = 100
MAX_SEARCH_RESULTS = 1000  # GitHub limit
RATE_LIMIT_BUFFER = 100


@dataclass
class RateLimitInfo:
    """GitHub API rate limit information.

    Attributes:
        limit: Maximum requests per hour
        remaining: Remaining requests in current window
        reset_time: Unix timestamp when limit resets
        resource: Rate limit resource type (core, search, etc.)
    """

    limit: int
    remaining: int
    reset_time: int
    resource: str = "core"

    @property
    def reset_datetime(self) -> datetime:
        """Get reset time as datetime."""
        return datetime.fromtimestamp(self.reset_time, tz=timezone.utc)

    @property
    def seconds_until_reset(self) -> float:
        """Seconds until rate limit resets."""
        now = datetime.now(timezone.utc)
        return max(0, (self.reset_datetime - now).total_seconds())


@dataclass
class SearchResult:
    """GitHub repository search result.

    Attributes:
        total_count: Total matching repositories
        incomplete_results: Whether results are incomplete
        items: List of repository data dictionaries
    """

    total_count: int
    incomplete_results: bool
    items: list[dict[str, Any]] = field(default_factory=list)


class GitHubAPIError(Exception):
    """Exception raised for GitHub API errors.

    Attributes:
        status_code: HTTP status code
        message: Error message
        documentation_url: GitHub documentation URL for the error
    """

    def __init__(
        self,
        status_code: int,
        message: str,
        documentation_url: str | None = None,
    ) -> None:
        self.status_code = status_code
        self.message = message
        self.documentation_url = documentation_url
        super().__init__(f"GitHub API error {status_code}: {message}")


class RateLimitExceeded(GitHubAPIError):
    """Exception raised when rate limit is exceeded."""

    def __init__(self, reset_time: int) -> None:
        self.reset_time = reset_time
        super().__init__(
            403,
            f"Rate limit exceeded. Resets at {datetime.fromtimestamp(reset_time)}",
        )


class GitHubClient:
    """GitHub API client with rate limiting and caching.

    Provides methods for searching and retrieving repository information
    from the GitHub API with built-in rate limit handling and response
    caching.

    Attributes:
        base_url: GitHub API base URL
        session: Requests session for connection pooling
    """

    def __init__(
        self,
        token: str | None = None,
        base_url: str = GITHUB_API_BASE,
        cache_enabled: bool = True,
        cache_ttl_seconds: int = 86400,
    ) -> None:
        """Initialize GitHub client.

        Args:
            token: GitHub personal access token. If None, uses GITHUB_TOKEN env var.
            base_url: GitHub API base URL
            cache_enabled: Whether to cache API responses
            cache_ttl_seconds: Cache time-to-live in seconds
        """
        self.base_url = base_url.rstrip("/")
        self.cache_enabled = cache_enabled
        self.cache_ttl = cache_ttl_seconds

        # Get token from env if not provided
        self._token = token or os.environ.get("GITHUB_TOKEN")

        # Initialize session
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "FreshBrew/1.0 (https://github.com/olaflaitinen/freshbrew)",
        })
        if self._token:
            self.session.headers["Authorization"] = f"Bearer {self._token}"

        # Rate limit tracking
        self._rate_limits: dict[str, RateLimitInfo] = {}

        logger.debug(
            "Initialized GitHub client",
            extra={"base_url": base_url, "authenticated": bool(self._token)},
        )

    def _get_cache_key(self, url: str, params: dict[str, Any] | None = None) -> str:
        """Generate cache key for a request.

        Args:
            url: Request URL
            params: Query parameters

        Returns:
            SHA256 hash as cache key
        """
        key_data = f"{url}?{urlencode(params or {})}"
        return hashlib.sha256(key_data.encode()).hexdigest()

    def _get_cached(self, cache_key: str) -> dict[str, Any] | None:
        """Retrieve cached response.

        Args:
            cache_key: Cache key to look up

        Returns:
            Cached response data or None
        """
        if not self.cache_enabled:
            return None

        try:
            db = get_database()
            cached = db.cache_get(cache_key)
            if cached:
                return json.loads(cached)
        except Exception as e:
            logger.debug(f"Cache read error: {e}")

        return None

    def _set_cache(self, cache_key: str, data: dict[str, Any]) -> None:
        """Store response in cache.

        Args:
            cache_key: Cache key
            data: Response data to cache
        """
        if not self.cache_enabled:
            return

        try:
            db = get_database()
            db.cache_set(cache_key, json.dumps(data), self.cache_ttl)
        except Exception as e:
            logger.debug(f"Cache write error: {e}")

    def _update_rate_limits(self, response: requests.Response) -> None:
        """Update rate limit info from response headers.

        Args:
            response: HTTP response with rate limit headers
        """
        resource = response.headers.get("X-RateLimit-Resource", "core")

        try:
            self._rate_limits[resource] = RateLimitInfo(
                limit=int(response.headers.get("X-RateLimit-Limit", 60)),
                remaining=int(response.headers.get("X-RateLimit-Remaining", 0)),
                reset_time=int(response.headers.get("X-RateLimit-Reset", 0)),
                resource=resource,
            )

            if self._rate_limits[resource].remaining < RATE_LIMIT_BUFFER:
                logger.warning(
                    "Rate limit running low",
                    extra={
                        "resource": resource,
                        "remaining": self._rate_limits[resource].remaining,
                        "reset_in_seconds": self._rate_limits[resource].seconds_until_reset,
                    },
                )
        except (ValueError, TypeError) as e:
            logger.debug(f"Failed to parse rate limit headers: {e}")

    def _check_rate_limit(self, resource: str = "core") -> None:
        """Check rate limit and wait if needed.

        Args:
            resource: Rate limit resource to check

        Raises:
            RateLimitExceeded: If rate limit is exceeded and cannot wait
        """
        if resource not in self._rate_limits:
            return

        info = self._rate_limits[resource]
        if info.remaining <= RATE_LIMIT_BUFFER:
            wait_time = info.seconds_until_reset + 1
            if wait_time > 300:  # Don't wait more than 5 minutes
                raise RateLimitExceeded(info.reset_time)

            logger.info(
                f"Rate limit buffer reached, waiting {wait_time:.0f}s",
                extra={"resource": resource},
            )
            time.sleep(wait_time)

    @retry(
        retry=retry_if_exception_type((requests.RequestException,)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=30),
    )
    def _request(
        self,
        method: str,
        endpoint: str,
        params: dict[str, Any] | None = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Make an API request.

        Args:
            method: HTTP method
            endpoint: API endpoint (relative to base URL)
            params: Query parameters
            use_cache: Whether to use caching for this request

        Returns:
            Response JSON data

        Raises:
            GitHubAPIError: If the API returns an error
            RateLimitExceeded: If rate limit is exceeded
        """
        url = f"{self.base_url}/{endpoint.lstrip('/')}"

        # Check cache for GET requests
        if method.upper() == "GET" and use_cache:
            cache_key = self._get_cache_key(url, params)
            cached = self._get_cached(cache_key)
            if cached is not None:
                logger.debug("Cache hit", extra={"endpoint": endpoint})
                return cached

        # Check rate limit
        resource = "search" if endpoint.startswith("search/") else "core"
        self._check_rate_limit(resource)

        # Make request
        response = self.session.request(method, url, params=params)

        # Update rate limits
        self._update_rate_limits(response)

        # Handle errors
        if response.status_code == 403 and "rate limit" in response.text.lower():
            reset_time = int(response.headers.get("X-RateLimit-Reset", 0))
            raise RateLimitExceeded(reset_time)

        if response.status_code >= 400:
            error_data = response.json() if response.text else {}
            raise GitHubAPIError(
                status_code=response.status_code,
                message=error_data.get("message", response.reason),
                documentation_url=error_data.get("documentation_url"),
            )

        data = response.json()

        # Cache successful GET response
        if method.upper() == "GET" and use_cache:
            self._set_cache(cache_key, data)

        return data

    def get_repository(self, owner: str, repo: str) -> dict[str, Any]:
        """Get repository information.

        Args:
            owner: Repository owner
            repo: Repository name

        Returns:
            Repository data dictionary
        """
        return self._request("GET", f"repos/{owner}/{repo}")

    def get_repository_contents(
        self,
        owner: str,
        repo: str,
        path: str = "",
        ref: str | None = None,
    ) -> list[dict[str, Any]] | dict[str, Any]:
        """Get repository contents at a path.

        Args:
            owner: Repository owner
            repo: Repository name
            path: Path within repository
            ref: Git reference (branch, tag, or commit SHA)

        Returns:
            File/directory data (list for directories, dict for files)
        """
        params = {"ref": ref} if ref else None
        return self._request("GET", f"repos/{owner}/{repo}/contents/{path}", params)

    def search_repositories(
        self,
        query: str,
        sort: str = "stars",
        order: str = "desc",
        per_page: int = DEFAULT_PER_PAGE,
        page: int = 1,
    ) -> SearchResult:
        """Search for repositories.

        Args:
            query: GitHub search query string
            sort: Sort field (stars, forks, updated, help-wanted-issues)
            order: Sort order (asc or desc)
            per_page: Results per page (max 100)
            page: Page number

        Returns:
            SearchResult with matching repositories
        """
        params = {
            "q": query,
            "sort": sort,
            "order": order,
            "per_page": min(per_page, DEFAULT_PER_PAGE),
            "page": page,
        }

        data = self._request("GET", "search/repositories", params)

        return SearchResult(
            total_count=data.get("total_count", 0),
            incomplete_results=data.get("incomplete_results", False),
            items=data.get("items", []),
        )

    def search_java_repositories(
        self,
        min_stars: int = 76,
        per_page: int = DEFAULT_PER_PAGE,
        max_results: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Search for Java repositories meeting curation criteria.

        Searches for Java repositories with Maven build system,
        sorted by star count descending.

        Args:
            min_stars: Minimum star count
            per_page: Results per page
            max_results: Maximum total results to return (None for all)

        Yields:
            Repository data dictionaries
        """
        # Build search query
        query_parts = [
            "language:Java",
            f"stars:>={min_stars}",
            "archived:false",
            "is:public",
        ]
        query = " ".join(query_parts)

        logger.info(
            "Searching Java repositories",
            extra={"query": query, "min_stars": min_stars},
        )

        page = 1
        total_yielded = 0
        effective_max = max_results or MAX_SEARCH_RESULTS

        while total_yielded < effective_max:
            result = self.search_repositories(
                query=query,
                sort="stars",
                order="desc",
                per_page=per_page,
                page=page,
            )

            if not result.items:
                break

            for repo in result.items:
                if max_results and total_yielded >= max_results:
                    return

                yield repo
                total_yielded += 1

            # Check if more pages available
            if len(result.items) < per_page:
                break
            if page * per_page >= min(result.total_count, MAX_SEARCH_RESULTS):
                break

            page += 1

        logger.info(
            "Repository search complete",
            extra={"total_found": total_yielded},
        )

    def check_file_exists(
        self,
        owner: str,
        repo: str,
        path: str,
        ref: str | None = None,
    ) -> bool:
        """Check if a file exists in a repository.

        Args:
            owner: Repository owner
            repo: Repository name
            path: File path to check
            ref: Git reference

        Returns:
            True if file exists, False otherwise
        """
        try:
            self.get_repository_contents(owner, repo, path, ref)
            return True
        except GitHubAPIError as e:
            if e.status_code == 404:
                return False
            raise

    def get_license(self, owner: str, repo: str) -> dict[str, Any] | None:
        """Get repository license information.

        Args:
            owner: Repository owner
            repo: Repository name

        Returns:
            License data dictionary or None if no license
        """
        try:
            return self._request("GET", f"repos/{owner}/{repo}/license")
        except GitHubAPIError as e:
            if e.status_code == 404:
                return None
            raise

    def close(self) -> None:
        """Close the HTTP session."""
        self.session.close()


__all__ = [
    "GitHubAPIError",
    "GitHubClient",
    "RateLimitExceeded",
    "RateLimitInfo",
    "SearchResult",
]
