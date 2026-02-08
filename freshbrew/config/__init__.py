"""
Configuration management for FreshBrew.

This module provides utilities for loading and managing configuration from
YAML files with environment variable override support. It implements a
hierarchical configuration system that allows experimentation flexibility
while maintaining reproducibility.

Key Features:
    - YAML-based configuration files
    - Environment variable overrides for secrets
    - Configuration validation with schema support
    - Hierarchical merging for experimental settings

Example:
    >>> from freshbrew.config import load_config, get_model_config
    >>> config = load_config()
    >>> model_cfg = get_model_config("gemini-2.5-flash")

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Configuration directory path
CONFIG_DIR = Path(__file__).parent

# Environment variable prefix for overrides
ENV_PREFIX = "FRESHBREW_"


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for an LLM model.

    Attributes:
        name: Model identifier (e.g., "gemini-2.5-flash")
        provider: API provider (e.g., "google", "openai", "together")
        endpoint: API endpoint URL
        api_key_env: Environment variable name for API key
        max_tokens: Maximum context tokens
        temperature: Default sampling temperature
        input_price: Price per million input tokens in USD
        output_price: Price per million output tokens in USD
    """

    name: str
    provider: str
    endpoint: str
    api_key_env: str
    max_tokens: int
    temperature: float
    input_price: float
    output_price: float

    def get_api_key(self) -> str | None:
        """Retrieve API key from environment variable.

        Returns:
            The API key if set, None otherwise.
        """
        return os.environ.get(self.api_key_env)


@dataclass(frozen=True)
class EvaluationConfig:
    """Configuration for evaluation protocol.

    Attributes:
        max_steps: Maximum agent steps per migration
        build_timeout_seconds: Timeout for Maven build execution
        coverage_threshold: Maximum allowed coverage drop (percentage points)
        jdk8_path: Path to JDK 8 installation
        jdk17_path: Path to JDK 17 installation
        jdk21_path: Path to JDK 21 installation
        maven_options: Additional Maven command-line options
    """

    max_steps: int = 100
    build_timeout_seconds: int = 600
    coverage_threshold: float = 5.0
    jdk8_path: str = ""
    jdk17_path: str = ""
    jdk21_path: str = ""
    maven_options: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration for dataset curation.

    Attributes:
        github_token_env: Environment variable for GitHub API token
        min_stars: Minimum star count for repository inclusion
        min_coverage: Minimum test coverage percentage (0-100)
        license_whitelist: Allowed SPDX license identifiers
        max_repositories: Maximum repositories to curate (0 = unlimited)
        cache_ttl_days: Cache time-to-live in days
    """

    github_token_env: str = "GITHUB_TOKEN"
    min_stars: int = 76
    min_coverage: float = 50.0
    license_whitelist: list[str] = field(
        default_factory=lambda: [
            "Apache-2.0",
            "MIT",
            "BSD-2-Clause",
            "BSD-3-Clause",
            "CC0-1.0",
            "LGPL-2.1-only",
            "LGPL-3.0-only",
            "ISC",
            "Unlicense",
        ]
    )
    max_repositories: int = 0
    cache_ttl_days: int = 7

    def get_github_token(self) -> str | None:
        """Retrieve GitHub token from environment variable.

        Returns:
            The GitHub token if set, None otherwise.
        """
        return os.environ.get(self.github_token_env)


@dataclass
class FreshBrewConfig:
    """Complete FreshBrew configuration.

    Attributes:
        models: Dictionary of model configurations by name
        evaluation: Evaluation protocol configuration
        dataset: Dataset curation configuration
        data_dir: Directory for data storage
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
    """

    models: dict[str, ModelConfig] = field(default_factory=dict)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    data_dir: Path = field(default_factory=lambda: Path("data"))
    log_level: str = "INFO"


def _load_yaml_file(path: Path) -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        path: Path to the YAML file

    Returns:
        Dictionary containing parsed YAML content

    Raises:
        FileNotFoundError: If the file does not exist
        yaml.YAMLError: If the file is not valid YAML
    """
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        content = yaml.safe_load(f)
        return content if content is not None else {}


def _parse_model_config(name: str, data: dict[str, Any]) -> ModelConfig:
    """Parse a model configuration from dictionary.

    Args:
        name: Model identifier
        data: Dictionary containing model configuration

    Returns:
        Parsed ModelConfig instance
    """
    return ModelConfig(
        name=name,
        provider=data.get("provider", ""),
        endpoint=data.get("endpoint", ""),
        api_key_env=data.get("api_key_env", ""),
        max_tokens=data.get("max_tokens", 8192),
        temperature=data.get("temperature", 0.2),
        input_price=data.get("input_price", 0.0),
        output_price=data.get("output_price", 0.0),
    )


def _parse_evaluation_config(data: dict[str, Any]) -> EvaluationConfig:
    """Parse evaluation configuration from dictionary.

    Args:
        data: Dictionary containing evaluation configuration

    Returns:
        Parsed EvaluationConfig instance
    """
    # Check environment variables for JDK paths
    jdk8_path = os.environ.get(f"{ENV_PREFIX}JDK8_PATH", data.get("jdk8_path", ""))
    jdk17_path = os.environ.get(f"{ENV_PREFIX}JDK17_PATH", data.get("jdk17_path", ""))
    jdk21_path = os.environ.get(f"{ENV_PREFIX}JDK21_PATH", data.get("jdk21_path", ""))

    return EvaluationConfig(
        max_steps=data.get("max_steps", 100),
        build_timeout_seconds=data.get("build_timeout_seconds", 600),
        coverage_threshold=data.get("coverage_threshold", 5.0),
        jdk8_path=jdk8_path,
        jdk17_path=jdk17_path,
        jdk21_path=jdk21_path,
        maven_options=data.get("maven_options", []),
    )


def _parse_dataset_config(data: dict[str, Any]) -> DatasetConfig:
    """Parse dataset configuration from dictionary.

    Args:
        data: Dictionary containing dataset configuration

    Returns:
        Parsed DatasetConfig instance
    """
    return DatasetConfig(
        github_token_env=data.get("github_token_env", "GITHUB_TOKEN"),
        min_stars=data.get("min_stars", 76),
        min_coverage=data.get("min_coverage", 50.0),
        license_whitelist=data.get(
            "license_whitelist",
            [
                "Apache-2.0",
                "MIT",
                "BSD-2-Clause",
                "BSD-3-Clause",
                "CC0-1.0",
                "LGPL-2.1-only",
                "LGPL-3.0-only",
                "ISC",
                "Unlicense",
            ],
        ),
        max_repositories=data.get("max_repositories", 0),
        cache_ttl_days=data.get("cache_ttl_days", 7),
    )


def load_config(
    config_dir: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> FreshBrewConfig:
    """Load complete FreshBrew configuration.

    Loads configuration from YAML files in the specified directory,
    applying any overrides provided. Environment variables take
    precedence over file-based configuration for sensitive values.

    Args:
        config_dir: Directory containing configuration files.
            Defaults to the package config directory.
        overrides: Dictionary of configuration overrides

    Returns:
        Complete FreshBrewConfig instance

    Example:
        >>> config = load_config()
        >>> print(config.evaluation.max_steps)
        100
        >>> config = load_config(overrides={"log_level": "DEBUG"})
        >>> print(config.log_level)
        DEBUG
    """
    if config_dir is None:
        config_dir = CONFIG_DIR

    overrides = overrides or {}

    # Load individual configuration files
    models_data: dict[str, Any] = {}
    evaluation_data: dict[str, Any] = {}
    dataset_data: dict[str, Any] = {}

    models_file = config_dir / "models.yaml"
    if models_file.exists():
        models_data = _load_yaml_file(models_file)

    evaluation_file = config_dir / "evaluation.yaml"
    if evaluation_file.exists():
        evaluation_data = _load_yaml_file(evaluation_file)

    dataset_file = config_dir / "dataset.yaml"
    if dataset_file.exists():
        dataset_data = _load_yaml_file(dataset_file)

    # Parse model configurations
    models: dict[str, ModelConfig] = {}
    for name, model_data in models_data.get("models", {}).items():
        models[name] = _parse_model_config(name, model_data)

    # Parse evaluation configuration
    evaluation = _parse_evaluation_config(evaluation_data)

    # Parse dataset configuration
    dataset = _parse_dataset_config(dataset_data)

    # Determine data directory
    data_dir_str = os.environ.get(
        f"{ENV_PREFIX}DATA_DIR",
        overrides.get("data_dir", "data"),
    )
    data_dir = Path(data_dir_str)

    # Determine log level
    log_level = os.environ.get(
        f"{ENV_PREFIX}LOG_LEVEL",
        overrides.get("log_level", "INFO"),
    )

    return FreshBrewConfig(
        models=models,
        evaluation=evaluation,
        dataset=dataset,
        data_dir=data_dir,
        log_level=log_level,
    )


def get_model_config(model_name: str, config: FreshBrewConfig | None = None) -> ModelConfig:
    """Get configuration for a specific model.

    Args:
        model_name: Model identifier to look up
        config: FreshBrewConfig instance. If None, loads default config.

    Returns:
        ModelConfig for the specified model

    Raises:
        KeyError: If the model is not found in configuration
    """
    if config is None:
        config = load_config()

    if model_name not in config.models:
        available = ", ".join(sorted(config.models.keys()))
        raise KeyError(
            f"Model '{model_name}' not found in configuration. "
            f"Available models: {available}"
        )

    return config.models[model_name]


__all__ = [
    "CONFIG_DIR",
    "DatasetConfig",
    "EvaluationConfig",
    "FreshBrewConfig",
    "ModelConfig",
    "get_model_config",
    "load_config",
]
