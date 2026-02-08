"""
Base agent interface for FreshBrew.

This module defines the abstract agent interface and data structures
used by all agent implementations. It provides the foundation for
the thought-action-observation loop.

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


class AgentStatus(Enum):
    """Agent execution status."""

    RUNNING = "running"
    SUCCESS = "success"
    FAILURE = "failure"
    TIMEOUT = "timeout"
    ERROR = "error"


@dataclass
class Message:
    """Conversation message.

    Attributes:
        role: Message role (system, user, assistant, tool)
        content: Message content
        tool_name: Tool name if tool message
        tool_input: Tool input if tool message
        timestamp: Message timestamp
    """

    role: str
    content: str
    tool_name: str | None = None
    tool_input: dict[str, Any] | None = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "role": self.role,
            "content": self.content,
            "tool_name": self.tool_name,
            "tool_input": self.tool_input,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass
class AgentState:
    """Current agent state.

    Attributes:
        repository_path: Path to repository being migrated
        target_jdk: Target JDK version
        step_count: Current step number
        messages: Conversation history
        status: Current status
        error_message: Error message if failed
        input_tokens: Total input tokens used
        output_tokens: Total output tokens generated
        cost_usd: Total cost in USD
    """

    repository_path: Path
    target_jdk: int
    step_count: int = 0
    messages: list[Message] = field(default_factory=list)
    status: AgentStatus = AgentStatus.RUNNING
    error_message: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        """Total tokens used."""
        return self.input_tokens + self.output_tokens

    def add_message(
        self,
        role: str,
        content: str,
        tool_name: str | None = None,
        tool_input: dict[str, Any] | None = None,
    ) -> None:
        """Add a message to history.

        Args:
            role: Message role
            content: Message content
            tool_name: Optional tool name
            tool_input: Optional tool input
        """
        self.messages.append(Message(
            role=role,
            content=content,
            tool_name=tool_name,
            tool_input=tool_input,
        ))

    def get_conversation_for_llm(self) -> list[dict[str, str]]:
        """Get conversation history formatted for LLM.

        Returns:
            List of message dictionaries with role and content
        """
        return [
            {"role": msg.role, "content": msg.content}
            for msg in self.messages
            if msg.role in ("system", "user", "assistant")
        ]


@dataclass
class AgentResult:
    """Result of agent execution.

    Attributes:
        success: Whether migration completed successfully
        status: Final status
        steps_taken: Number of steps executed
        input_tokens: Total input tokens
        output_tokens: Total output tokens
        cost_usd: Total cost
        duration_seconds: Execution duration
        error_message: Error message if failed
        final_message: Agent's final message
        trace: Complete message trace
    """

    success: bool
    status: AgentStatus
    steps_taken: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    duration_seconds: float
    error_message: str = ""
    final_message: str = ""
    trace: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "success": self.success,
            "status": self.status.value,
            "steps_taken": self.steps_taken,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
            "cost_usd": self.cost_usd,
            "duration_seconds": self.duration_seconds,
            "error_message": self.error_message,
            "final_message": self.final_message,
        }


class BaseAgent(ABC):
    """Abstract base class for migration agents.

    Defines the interface all agent implementations must follow,
    including reset, step, and run methods.
    """

    @abstractmethod
    def reset(self, repository_path: Path, target_jdk: int) -> AgentState:
        """Reset agent state for new migration.

        Args:
            repository_path: Path to repository
            target_jdk: Target JDK version (17 or 21)

        Returns:
            Initial agent state
        """
        pass

    @abstractmethod
    def step(self, state: AgentState) -> AgentState:
        """Execute a single agent step.

        A step consists of:
        1. Generate thought and action from LLM
        2. Parse and execute action
        3. Format observation
        4. Update state

        Args:
            state: Current agent state

        Returns:
            Updated agent state
        """
        pass

    @abstractmethod
    def run(
        self,
        repository_path: Path,
        target_jdk: int,
        max_steps: int = 100,
    ) -> AgentResult:
        """Run complete migration loop.

        Args:
            repository_path: Path to repository
            target_jdk: Target JDK version
            max_steps: Maximum steps allowed

        Returns:
            AgentResult with execution details
        """
        pass


__all__ = [
    "AgentResult",
    "AgentState",
    "AgentStatus",
    "BaseAgent",
    "Message",
]
