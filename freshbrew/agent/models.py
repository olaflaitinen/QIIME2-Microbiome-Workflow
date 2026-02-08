"""
LLM backend implementations for FreshBrew.

This module provides unified LLM interfaces for multiple providers
including Google Gemini, OpenAI, and Together.ai. It implements
cost tracking and token counting for evaluation metrics.

Supported Providers:
    - Google Generative AI (Gemini)
    - OpenAI (GPT-4, o3-mini)
    - Together.ai (DeepSeek, Qwen, Arcee)

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from freshbrew.config import ModelConfig
from freshbrew.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class LLMResponse:
    """Response from LLM generation.

    Attributes:
        content: Generated text content
        input_tokens: Number of input tokens
        output_tokens: Number of output tokens
        cost_usd: Cost in USD
        finish_reason: Why generation stopped
        model: Model used
    """

    content: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    finish_reason: str = "stop"
    model: str = ""

    @property
    def total_tokens(self) -> int:
        """Total tokens used."""
        return self.input_tokens + self.output_tokens


class AbstractLLM(ABC):
    """Abstract base class for LLM backends.

    Provides unified interface for generating completions across
    different providers with cost tracking.
    """

    def __init__(self, config: ModelConfig) -> None:
        """Initialize LLM backend.

        Args:
            config: Model configuration
        """
        self.config = config
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost = 0.0

    def _calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost for token usage.

        Args:
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens

        Returns:
            Cost in USD
        """
        input_cost = (input_tokens / 1_000_000) * self.config.input_price
        output_cost = (output_tokens / 1_000_000) * self.config.output_price
        return input_cost + output_cost

    def _update_totals(self, response: LLMResponse) -> None:
        """Update running totals.

        Args:
            response: LLM response with token counts
        """
        self.total_input_tokens += response.input_tokens
        self.total_output_tokens += response.output_tokens
        self.total_cost += response.cost_usd

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Generate completion from messages.

        Args:
            messages: List of conversation messages
            temperature: Sampling temperature (overrides config)
            max_tokens: Maximum output tokens

        Returns:
            LLMResponse with generated content
        """
        pass

    def get_usage(self) -> dict[str, Any]:
        """Get cumulative usage statistics.

        Returns:
            Dictionary with token counts and cost
        """
        return {
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "cost_usd": self.total_cost,
        }

    def reset_usage(self) -> None:
        """Reset usage counters."""
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost = 0.0


class GeminiLLM(AbstractLLM):
    """Google Gemini LLM backend."""

    def __init__(self, config: ModelConfig) -> None:
        """Initialize Gemini backend.

        Args:
            config: Model configuration
        """
        super().__init__(config)
        self._client = None

    def _get_client(self) -> Any:
        """Get or create Gemini client."""
        if self._client is None:
            import google.generativeai as genai

            api_key = self.config.get_api_key()
            if not api_key:
                raise ValueError(
                    f"API key not set. Set {self.config.api_key_env} environment variable."
                )

            genai.configure(api_key=api_key)
            self._client = genai.GenerativeModel(self.config.name)

        return self._client

    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Generate completion using Gemini.

        Args:
            messages: Conversation messages
            temperature: Sampling temperature
            max_tokens: Maximum output tokens

        Returns:
            LLMResponse
        """
        import google.generativeai as genai

        client = self._get_client()

        # Convert messages to Gemini format
        contents: list[dict[str, Any]] = []
        system_instruction = None

        for msg in messages:
            role = msg["role"]
            content = msg["content"]

            if role == "system":
                system_instruction = content
            elif role == "user":
                contents.append({"role": "user", "parts": [content]})
            elif role == "assistant":
                contents.append({"role": "model", "parts": [content]})

        # Configure generation
        generation_config = genai.GenerationConfig(
            temperature=temperature or self.config.temperature,
            max_output_tokens=max_tokens or 4096,
        )

        # Generate
        if system_instruction:
            model = genai.GenerativeModel(
                self.config.name,
                system_instruction=system_instruction,
            )
            response = model.generate_content(
                contents,
                generation_config=generation_config,
            )
        else:
            response = client.generate_content(
                contents,
                generation_config=generation_config,
            )

        # Extract usage
        usage = response.usage_metadata
        input_tokens = usage.prompt_token_count if usage else 0
        output_tokens = usage.candidates_token_count if usage else 0
        cost = self._calculate_cost(input_tokens, output_tokens)

        result = LLMResponse(
            content=response.text if response.text else "",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            finish_reason=response.candidates[0].finish_reason.name if response.candidates else "stop",
            model=self.config.name,
        )

        self._update_totals(result)
        return result


class OpenAILLM(AbstractLLM):
    """OpenAI LLM backend."""

    def __init__(self, config: ModelConfig) -> None:
        """Initialize OpenAI backend.

        Args:
            config: Model configuration
        """
        super().__init__(config)
        self._client = None

    def _get_client(self) -> Any:
        """Get or create OpenAI client."""
        if self._client is None:
            from openai import OpenAI

            api_key = self.config.get_api_key()
            if not api_key:
                raise ValueError(
                    f"API key not set. Set {self.config.api_key_env} environment variable."
                )

            self._client = OpenAI(api_key=api_key)

        return self._client

    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Generate completion using OpenAI.

        Args:
            messages: Conversation messages
            temperature: Sampling temperature
            max_tokens: Maximum output tokens

        Returns:
            LLMResponse
        """
        client = self._get_client()

        response = client.chat.completions.create(
            model=self.config.name,
            messages=messages,  # type: ignore
            temperature=temperature or self.config.temperature,
            max_tokens=max_tokens or 4096,
        )

        choice = response.choices[0]
        usage = response.usage

        input_tokens = usage.prompt_tokens if usage else 0
        output_tokens = usage.completion_tokens if usage else 0
        cost = self._calculate_cost(input_tokens, output_tokens)

        result = LLMResponse(
            content=choice.message.content or "",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            finish_reason=choice.finish_reason or "stop",
            model=self.config.name,
        )

        self._update_totals(result)
        return result


class TogetherLLM(AbstractLLM):
    """Together.ai LLM backend (OpenAI-compatible API)."""

    def __init__(self, config: ModelConfig) -> None:
        """Initialize Together.ai backend.

        Args:
            config: Model configuration
        """
        super().__init__(config)
        self._client = None

    def _get_client(self) -> Any:
        """Get or create Together client."""
        if self._client is None:
            from openai import OpenAI

            api_key = self.config.get_api_key()
            if not api_key:
                raise ValueError(
                    f"API key not set. Set {self.config.api_key_env} environment variable."
                )

            self._client = OpenAI(
                api_key=api_key,
                base_url=self.config.endpoint,
            )

        return self._client

    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Generate completion using Together.ai.

        Args:
            messages: Conversation messages
            temperature: Sampling temperature
            max_tokens: Maximum output tokens

        Returns:
            LLMResponse
        """
        client = self._get_client()

        response = client.chat.completions.create(
            model=self.config.name,
            messages=messages,  # type: ignore
            temperature=temperature or self.config.temperature,
            max_tokens=max_tokens or 4096,
        )

        choice = response.choices[0]
        usage = response.usage

        input_tokens = usage.prompt_tokens if usage else 0
        output_tokens = usage.completion_tokens if usage else 0
        cost = self._calculate_cost(input_tokens, output_tokens)

        result = LLMResponse(
            content=choice.message.content or "",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            finish_reason=choice.finish_reason or "stop",
            model=self.config.name,
        )

        self._update_totals(result)
        return result


def create_llm(config: ModelConfig) -> AbstractLLM:
    """Create LLM backend from configuration.

    Args:
        config: Model configuration

    Returns:
        Appropriate LLM backend instance

    Raises:
        ValueError: If provider is not supported
    """
    provider = config.provider.lower()

    if provider == "google":
        return GeminiLLM(config)
    elif provider == "openai":
        return OpenAILLM(config)
    elif provider == "together":
        return TogetherLLM(config)
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")


__all__ = [
    "AbstractLLM",
    "GeminiLLM",
    "LLMResponse",
    "OpenAILLM",
    "TogetherLLM",
    "create_llm",
]
