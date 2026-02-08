"""
Agent framework for FreshBrew.

This module provides the CodeAct agent implementation for autonomous
Java code migration. It implements the thought-action-observation loop
with multi-model LLM support and tool execution.

Key Components:
    - BaseAgent: Abstract agent interface
    - CodeActAgent: CodeAct implementation
    - Tool definitions for file ops, Maven, and web search
    - Multi-model LLM backends

Example:
    >>> from freshbrew.agent import CodeActAgent
    >>> from freshbrew.config import get_model_config
    >>> agent = CodeActAgent(model_config=get_model_config("gemini-2.5-flash"))
    >>> result = agent.run(repo_path, target_jdk=17)

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from freshbrew.agent.base import AgentResult, AgentState, BaseAgent
from freshbrew.agent.codeact import CodeActAgent
from freshbrew.agent.models import AbstractLLM, GeminiLLM, OpenAILLM, TogetherLLM, create_llm
from freshbrew.agent.prompts import CODEACT_SYSTEM_PROMPT, get_migration_prompt
from freshbrew.agent.tools import (
    Tool,
    ToolRegistry,
    ToolResult,
    create_default_tools,
)

__all__ = [
    "AbstractLLM",
    "AgentResult",
    "AgentState",
    "BaseAgent",
    "CODEACT_SYSTEM_PROMPT",
    "CodeActAgent",
    "GeminiLLM",
    "OpenAILLM",
    "TogetherLLM",
    "Tool",
    "ToolRegistry",
    "ToolResult",
    "create_default_tools",
    "create_llm",
    "get_migration_prompt",
]
