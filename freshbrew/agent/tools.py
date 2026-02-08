"""
Tool definitions for FreshBrew agent.

This module defines the tools available to the agent during migration,
including file operations, Maven execution, and web search. Tools are
the primary interface through which the agent interacts with the
repository and environment.

Available Tools:
    - read_file: Read file contents
    - write_file: Write content to file
    - list_dir: List directory contents
    - maven_verify: Run Maven build
    - web_search: Search the web

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from freshbrew.utils.logging_config import get_logger
from freshbrew.utils.validation import validate_path

logger = get_logger(__name__)


@dataclass
class ToolResult:
    """Result of tool execution.

    Attributes:
        success: Whether execution succeeded
        output: Tool output (string or structured data)
        error: Error message if failed
    """

    success: bool
    output: str
    error: str = ""

    def to_observation(self) -> str:
        """Format as observation for agent.

        Returns:
            Formatted observation string
        """
        if self.success:
            return self.output
        return f"Error: {self.error}"


class ToolFunction(Protocol):
    """Protocol for tool functions."""

    def __call__(self, **kwargs: Any) -> ToolResult:
        """Execute tool with keyword arguments."""
        ...


@dataclass
class Tool:
    """Tool definition.

    Attributes:
        name: Tool name
        description: Human-readable description
        parameters: JSON schema for parameters
        function: Implementation function
    """

    name: str
    description: str
    parameters: dict[str, Any]
    function: Callable[..., ToolResult]

    def to_schema(self) -> dict[str, Any]:
        """Convert to function schema for LLM.

        Returns:
            OpenAI-compatible function schema
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def execute(self, **kwargs: Any) -> ToolResult:
        """Execute the tool.

        Args:
            **kwargs: Tool arguments

        Returns:
            ToolResult with output or error
        """
        try:
            return self.function(**kwargs)
        except Exception as e:
            logger.exception(f"Tool {self.name} failed")
            return ToolResult(success=False, output="", error=str(e))


class ToolRegistry:
    """Registry of available tools.

    Manages tool registration and lookup for the agent.
    """

    def __init__(self) -> None:
        """Initialize empty registry."""
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Register a tool.

        Args:
            tool: Tool to register
        """
        self._tools[tool.name] = tool
        logger.debug(f"Registered tool: {tool.name}")

    def get(self, name: str) -> Tool | None:
        """Get tool by name.

        Args:
            name: Tool name

        Returns:
            Tool if found, None otherwise
        """
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        """List all registered tools.

        Returns:
            List of tools
        """
        return list(self._tools.values())

    def get_schemas(self) -> list[dict[str, Any]]:
        """Get function schemas for all tools.

        Returns:
            List of OpenAI-compatible function schemas
        """
        return [tool.to_schema() for tool in self._tools.values()]

    def execute(self, name: str, **kwargs: Any) -> ToolResult:
        """Execute a tool by name.

        Args:
            name: Tool name
            **kwargs: Tool arguments

        Returns:
            ToolResult
        """
        tool = self.get(name)
        if tool is None:
            return ToolResult(
                success=False,
                output="",
                error=f"Unknown tool: {name}",
            )
        return tool.execute(**kwargs)


# Tool implementation functions


def read_file_impl(path: str, base_dir: Path | None = None) -> ToolResult:
    """Read file contents.

    Args:
        path: File path (relative or absolute)
        base_dir: Base directory for relative paths

    Returns:
        ToolResult with file contents
    """
    try:
        file_path = Path(path)
        if base_dir and not file_path.is_absolute():
            file_path = base_dir / file_path

        file_path = validate_path(file_path, must_exist=True, must_be_file=True)

        # Read with encoding handling
        content = file_path.read_text(encoding="utf-8", errors="replace")

        # Truncate very large files
        max_chars = 100000
        if len(content) > max_chars:
            content = content[:max_chars] + f"\n\n[Truncated, {len(content)} total chars]"

        return ToolResult(success=True, output=content)

    except Exception as e:
        return ToolResult(success=False, output="", error=str(e))


def write_file_impl(
    path: str,
    content: str,
    base_dir: Path | None = None,
) -> ToolResult:
    """Write content to file.

    Args:
        path: File path
        content: Content to write
        base_dir: Base directory for relative paths

    Returns:
        ToolResult indicating success
    """
    try:
        file_path = Path(path)
        if base_dir and not file_path.is_absolute():
            file_path = base_dir / file_path

        # Create parent directories
        file_path.parent.mkdir(parents=True, exist_ok=True)

        # Write file
        file_path.write_text(content, encoding="utf-8")

        return ToolResult(
            success=True,
            output=f"Successfully wrote {len(content)} characters to {path}",
        )

    except Exception as e:
        return ToolResult(success=False, output="", error=str(e))


def list_dir_impl(path: str, base_dir: Path | None = None) -> ToolResult:
    """List directory contents.

    Args:
        path: Directory path
        base_dir: Base directory for relative paths

    Returns:
        ToolResult with directory listing
    """
    try:
        dir_path = Path(path)
        if base_dir and not dir_path.is_absolute():
            dir_path = base_dir / dir_path

        dir_path = validate_path(dir_path, must_exist=True, must_be_dir=True)

        entries: list[str] = []
        for entry in sorted(dir_path.iterdir()):
            prefix = "[dir] " if entry.is_dir() else "[file]"
            entries.append(f"{prefix} {entry.name}")

        if not entries:
            return ToolResult(success=True, output="(empty directory)")

        return ToolResult(success=True, output="\n".join(entries))

    except Exception as e:
        return ToolResult(success=False, output="", error=str(e))


def maven_verify_impl(
    clean: bool = True,
    jdk_version: int | None = None,
    base_dir: Path | None = None,
    timeout: int = 600,
) -> ToolResult:
    """Run Maven verify.

    Args:
        clean: Whether to run clean first
        jdk_version: JDK version to use
        base_dir: Project directory
        timeout: Build timeout in seconds

    Returns:
        ToolResult with build result
    """
    try:
        if base_dir is None:
            return ToolResult(
                success=False,
                output="",
                error="No project directory specified",
            )

        # Build command
        goals = ["clean", "verify"] if clean else ["verify"]
        cmd = ["mvn", "-B", "-q", *goals]

        # Set up environment
        env = os.environ.copy()

        # Set JAVA_HOME if JDK version specified
        if jdk_version:
            java_home_var = f"JAVA{jdk_version}_HOME"
            java_home = os.environ.get(java_home_var)
            if java_home:
                env["JAVA_HOME"] = java_home
                env["PATH"] = f"{java_home}/bin{os.pathsep}{env.get('PATH', '')}"

        # Execute
        result = subprocess.run(
            cmd,
            cwd=base_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

        # Check result
        success = result.returncode == 0 and "BUILD SUCCESS" in result.stdout

        output_parts = []
        if result.stdout:
            output_parts.append("STDOUT:\n" + result.stdout[-5000:])
        if result.stderr:
            output_parts.append("STDERR:\n" + result.stderr[-2000:])

        output = "\n\n".join(output_parts) if output_parts else "(no output)"

        if success:
            return ToolResult(
                success=True,
                output=f"BUILD SUCCESS\n\n{output}",
            )
        else:
            return ToolResult(
                success=True,  # Tool executed successfully, but build failed
                output=f"BUILD FAILURE (exit code {result.returncode})\n\n{output}",
            )

    except subprocess.TimeoutExpired:
        return ToolResult(
            success=False,
            output="",
            error=f"Build timed out after {timeout} seconds",
        )
    except Exception as e:
        return ToolResult(success=False, output="", error=str(e))


def web_search_impl(
    query: str,
    max_results: int = 5,
) -> ToolResult:
    """Search the web using DuckDuckGo.

    Args:
        query: Search query
        max_results: Maximum results to return

    Returns:
        ToolResult with search results
    """
    try:
        from duckduckgo_search import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))

        if not results:
            return ToolResult(
                success=True,
                output="No results found for query.",
            )

        formatted: list[str] = []
        for i, result in enumerate(results, 1):
            formatted.append(
                f"{i}. {result.get('title', 'No title')}\n"
                f"   URL: {result.get('href', 'N/A')}\n"
                f"   {result.get('body', 'No description')}"
            )

        return ToolResult(success=True, output="\n\n".join(formatted))

    except ImportError:
        return ToolResult(
            success=False,
            output="",
            error="duckduckgo-search package not installed",
        )
    except Exception as e:
        return ToolResult(success=False, output="", error=str(e))


def create_default_tools(base_dir: Path | None = None) -> ToolRegistry:
    """Create registry with default tools.

    Args:
        base_dir: Base directory for file operations

    Returns:
        ToolRegistry with all default tools
    """
    registry = ToolRegistry()

    # Read file tool
    registry.register(Tool(
        name="read_file",
        description="Read the contents of a file at the given path",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file to read (relative to project root)",
                },
            },
            "required": ["path"],
        },
        function=lambda path: read_file_impl(path, base_dir),
    ))

    # Write file tool
    registry.register(Tool(
        name="write_file",
        description="Write content to a file at the given path, creating it if needed",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file to write",
                },
                "content": {
                    "type": "string",
                    "description": "Content to write to the file",
                },
            },
            "required": ["path", "content"],
        },
        function=lambda path, content: write_file_impl(path, content, base_dir),
    ))

    # List directory tool
    registry.register(Tool(
        name="list_dir",
        description="List the contents of a directory",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the directory to list",
                },
            },
            "required": ["path"],
        },
        function=lambda path: list_dir_impl(path, base_dir),
    ))

    # Maven verify tool
    registry.register(Tool(
        name="maven_verify",
        description="Run Maven clean verify to compile and test the project",
        parameters={
            "type": "object",
            "properties": {
                "clean": {
                    "type": "boolean",
                    "description": "Whether to run 'clean' before 'verify'",
                    "default": True,
                },
            },
        },
        function=lambda clean=True: maven_verify_impl(clean, base_dir=base_dir),
    ))

    # Web search tool
    registry.register(Tool(
        name="web_search",
        description="Search the web for information about Java migration, APIs, etc.",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of results",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
        function=web_search_impl,
    ))

    return registry


__all__ = [
    "Tool",
    "ToolRegistry",
    "ToolResult",
    "create_default_tools",
]
