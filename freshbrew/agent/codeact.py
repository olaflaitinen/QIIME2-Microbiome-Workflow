"""
CodeAct agent implementation for FreshBrew.

This module implements the CodeAct agent pattern with thought-action-observation
loops for autonomous Java code migration. It parses model outputs, executes
tools, and manages the conversation state.

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from freshbrew.agent.base import AgentResult, AgentState, AgentStatus, BaseAgent
from freshbrew.agent.models import AbstractLLM, LLMResponse, create_llm
from freshbrew.agent.prompts import CODEACT_SYSTEM_PROMPT, get_migration_prompt
from freshbrew.agent.tools import ToolRegistry, ToolResult, create_default_tools
from freshbrew.config import ModelConfig, get_model_config
from freshbrew.utils.logging_config import get_logger

logger = get_logger(__name__)


class CodeActAgent(BaseAgent):
    """CodeAct agent for Java migration.

    Implements the thought-action-observation loop pattern where
    the agent reasons about the task, selects and executes tools,
    and observes results to continue or complete the migration.

    Attributes:
        llm: LLM backend for generation
        tools: Tool registry for actions
        max_steps: Maximum steps per migration
        temperature: Sampling temperature
    """

    # Regex patterns for parsing agent output
    ACTION_PATTERN = re.compile(
        r"ACTION:\s*(\w+)\s*```(?:json)?\s*(\{.*?\})\s*```",
        re.DOTALL | re.IGNORECASE,
    )
    FINAL_ANSWER_PATTERN = re.compile(
        r"FINAL ANSWER:\s*(.+)",
        re.DOTALL | re.IGNORECASE,
    )

    def __init__(
        self,
        model_config: ModelConfig | None = None,
        model_name: str | None = None,
        llm: AbstractLLM | None = None,
        max_steps: int = 100,
        temperature: float = 0.2,
    ) -> None:
        """Initialize CodeAct agent.

        Args:
            model_config: Model configuration. Takes precedence.
            model_name: Model name to load config for.
            llm: Pre-configured LLM instance.
            max_steps: Maximum steps per migration.
            temperature: Sampling temperature.
        """
        self.max_steps = max_steps
        self.temperature = temperature

        # Set up LLM
        if llm is not None:
            self.llm = llm
        elif model_config is not None:
            self.llm = create_llm(model_config)
        elif model_name is not None:
            config = get_model_config(model_name)
            self.llm = create_llm(config)
        else:
            # Default to gemini-2.5-flash
            try:
                config = get_model_config("gemini-2.5-flash")
                self.llm = create_llm(config)
            except KeyError:
                raise ValueError(
                    "Must provide model_config, model_name, or llm"
                )

        self.tools: ToolRegistry | None = None

        logger.info(
            "Initialized CodeActAgent",
            extra={
                "model": self.llm.config.name,
                "max_steps": max_steps,
            },
        )

    def reset(self, repository_path: Path, target_jdk: int) -> AgentState:
        """Reset agent for new migration.

        Args:
            repository_path: Path to repository
            target_jdk: Target JDK version

        Returns:
            Initial agent state
        """
        # Create tools with repository as base dir
        self.tools = create_default_tools(repository_path)

        # Reset LLM usage tracking
        self.llm.reset_usage()

        # Create initial state with system and task prompts
        state = AgentState(
            repository_path=repository_path,
            target_jdk=target_jdk,
        )

        state.add_message("system", CODEACT_SYSTEM_PROMPT)
        state.add_message("user", get_migration_prompt(target_jdk))

        logger.info(
            "Agent reset for migration",
            extra={
                "repository": str(repository_path),
                "target_jdk": target_jdk,
            },
        )

        return state

    def _parse_action(self, content: str) -> tuple[str | None, dict[str, Any] | None]:
        """Parse action from model output.

        Args:
            content: Model-generated content

        Returns:
            Tuple of (tool_name, arguments) or (None, None)
        """
        match = self.ACTION_PATTERN.search(content)
        if match:
            tool_name = match.group(1).strip()
            try:
                args = json.loads(match.group(2))
                return tool_name, args
            except json.JSONDecodeError:
                logger.warning(f"Failed to parse action arguments: {match.group(2)}")
                return tool_name, {}

        return None, None

    def _check_final_answer(self, content: str) -> tuple[bool, str]:
        """Check if output contains final answer.

        Args:
            content: Model-generated content

        Returns:
            Tuple of (is_final, answer_text)
        """
        match = self.FINAL_ANSWER_PATTERN.search(content)
        if match:
            answer = match.group(1).strip()
            return True, answer
        return False, ""

    def _execute_action(
        self,
        tool_name: str,
        args: dict[str, Any],
    ) -> ToolResult:
        """Execute a tool action.

        Args:
            tool_name: Name of tool to execute
            args: Tool arguments

        Returns:
            ToolResult
        """
        if self.tools is None:
            return ToolResult(
                success=False,
                output="",
                error="Tools not initialized",
            )

        logger.debug(
            f"Executing tool: {tool_name}",
            extra={"args": args},
        )

        return self.tools.execute(tool_name, **args)

    def step(self, state: AgentState) -> AgentState:
        """Execute a single step.

        Args:
            state: Current state

        Returns:
            Updated state
        """
        state.step_count += 1

        logger.debug(
            f"Step {state.step_count}",
            extra={"status": state.status.value},
        )

        # Generate response
        try:
            messages = state.get_conversation_for_llm()
            response: LLMResponse = self.llm.generate(
                messages=messages,
                temperature=self.temperature,
            )

            # Update token counts
            state.input_tokens += response.input_tokens
            state.output_tokens += response.output_tokens
            state.cost_usd += response.cost_usd

            content = response.content

        except Exception as e:
            logger.exception("LLM generation failed")
            state.status = AgentStatus.ERROR
            state.error_message = f"LLM error: {e}"
            return state

        # Add assistant message
        state.add_message("assistant", content)

        # Check for final answer
        is_final, answer = self._check_final_answer(content)
        if is_final:
            # Determine success from answer content
            success_keywords = ["success", "completed", "pass", "compiles"]
            is_success = any(kw in answer.lower() for kw in success_keywords)

            state.status = AgentStatus.SUCCESS if is_success else AgentStatus.FAILURE
            logger.info(
                "Agent completed",
                extra={
                    "success": is_success,
                    "steps": state.step_count,
                    "answer": answer[:200],
                },
            )
            return state

        # Parse and execute action
        tool_name, args = self._parse_action(content)
        if tool_name and args is not None:
            result = self._execute_action(tool_name, args)

            # Format observation
            observation = f"OBSERVATION:\n{result.to_observation()}"
            state.add_message("user", observation)

            logger.debug(
                f"Tool executed: {tool_name}",
                extra={
                    "success": result.success,
                    "output_length": len(result.output),
                },
            )
        else:
            # No valid action found, prompt to continue
            state.add_message(
                "user",
                "Please provide your next ACTION using the specified format, "
                "or FINAL ANSWER if the migration is complete.",
            )

        return state

    def run(
        self,
        repository_path: Path,
        target_jdk: int,
        max_steps: int | None = None,
    ) -> AgentResult:
        """Run complete migration.

        Args:
            repository_path: Path to repository
            target_jdk: Target JDK version
            max_steps: Override max steps

        Returns:
            AgentResult with execution details
        """
        max_steps = max_steps or self.max_steps
        start_time = time.time()

        logger.info(
            "Starting migration",
            extra={
                "repository": str(repository_path),
                "target_jdk": target_jdk,
                "max_steps": max_steps,
            },
        )

        # Initialize
        state = self.reset(repository_path, target_jdk)

        # Run loop
        while state.status == AgentStatus.RUNNING and state.step_count < max_steps:
            state = self.step(state)

        # Handle timeout
        if state.status == AgentStatus.RUNNING:
            state.status = AgentStatus.TIMEOUT
            state.error_message = f"Exceeded maximum steps ({max_steps})"

        duration = time.time() - start_time

        # Build result
        result = AgentResult(
            success=state.status == AgentStatus.SUCCESS,
            status=state.status,
            steps_taken=state.step_count,
            input_tokens=state.input_tokens,
            output_tokens=state.output_tokens,
            cost_usd=state.cost_usd,
            duration_seconds=duration,
            error_message=state.error_message,
            final_message=state.messages[-1].content if state.messages else "",
            trace=[msg.to_dict() for msg in state.messages],
        )

        logger.info(
            "Migration completed",
            extra={
                "success": result.success,
                "status": result.status.value,
                "steps": result.steps_taken,
                "duration_seconds": round(duration, 2),
                "cost_usd": round(result.cost_usd, 4),
            },
        )

        return result


__all__ = [
    "CodeActAgent",
]
