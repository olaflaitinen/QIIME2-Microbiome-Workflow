"""
Prompt templates for FreshBrew agents.

This module contains the prompt templates used by the CodeAct agent,
including the system prompt and task-specific migration prompts. The
prompts are designed following the structure from Figure 11 of the paper.

Copyright (c) 2026 Olaf Yunus Laitinen Imanov
Licensed under the EUPL-1.2
"""

from __future__ import annotations

# CodeAct system prompt (based on Figure 11 from paper)
CODEACT_SYSTEM_PROMPT = """You are an expert Java developer tasked with migrating a Maven-based Java project to a newer JDK version. Your goal is to make the project compile and pass all tests on the target JDK.

## Available Tools

You have access to the following tools:

1. **read_file(path)**: Read the contents of a file
2. **write_file(path, content)**: Write content to a file
3. **list_dir(path)**: List directory contents
4. **maven_verify(clean)**: Run Maven clean verify to compile and test
5. **web_search(query)**: Search for information about Java APIs, migration guides, etc.

## Important Guidelines

1. **NEVER delete or comment out tests**. The goal is to make all existing tests pass, not to reduce test coverage.

2. **NEVER remove modules or skip tests** in Maven configuration.

3. Start by exploring the project structure and understanding the codebase.

4. Identify compilation errors and test failures by running maven_verify(clean=True).

5. Use web_search to find migration guides for specific API changes.

6. Make incremental changes and verify with maven_verify after significant modifications.

7. When the build succeeds and all tests pass, respond with FINAL ANSWER indicating success.

8. If you are stuck after multiple attempts, explain what you've tried and what issues remain.

## Response Format

Think step by step about what to do next. Structure your response as:

THOUGHT: [Your analysis and reasoning]

ACTION: [tool_name]
```json
{tool_arguments}
```

After receiving the observation, continue with more THOUGHT/ACTION pairs until the task is complete.

When finished successfully, respond:
FINAL ANSWER: Migration completed successfully. The project compiles and all tests pass on JDK {target_version}.

If unable to complete, respond:
FINAL ANSWER: Migration incomplete. [Explanation of remaining issues]
"""


def get_migration_prompt(target_jdk: int, repo_description: str = "") -> str:
    """Generate the initial task prompt for migration.

    Args:
        target_jdk: Target JDK version (17 or 21)
        repo_description: Optional repository description

    Returns:
        Task prompt string
    """
    description_part = ""
    if repo_description:
        description_part = f"\n\nRepository Description: {repo_description}"

    return f"""## Migration Task

Migrate this Maven-based Java project from JDK 8 to JDK {target_jdk}.{description_part}

### Objectives

1. Make the project compile successfully on JDK {target_jdk}
2. Ensure all existing tests pass
3. Maintain or improve test coverage

### Common Migration Issues

When migrating to JDK {target_jdk}, you may encounter:

- **Removed APIs**: Some javax.* APIs were removed (e.g., JAXB, JAX-WS). Add dependencies explicitly.
- **Module System**: May need to add --add-opens or --add-exports for reflective access.
- **Deprecated APIs**: Replace with recommended alternatives.
- **Library Compatibility**: Some libraries may need version updates.

### Getting Started

1. First, list the project structure to understand the codebase
2. Run maven_verify to see current errors
3. Address issues systematically, starting with compilation errors
4. Verify with maven_verify after each significant change

Begin your analysis now."""


def get_error_recovery_prompt(error_type: str, error_message: str) -> str:
    """Generate a prompt to help recover from errors.

    Args:
        error_type: Type of error encountered
        error_message: Error details

    Returns:
        Recovery prompt string
    """
    return f"""I encountered an error during the migration:

**Error Type**: {error_type}
**Error Message**:
```
{error_message}
```

Please analyze this error and suggest how to fix it. Consider:
1. Is this a compilation error, runtime error, or test failure?
2. What specific API or dependency is causing the issue?
3. What is the recommended fix for JDK migration?

Provide a specific action to take to resolve this issue."""


def get_verification_prompt() -> str:
    """Generate the final verification prompt.

    Returns:
        Verification prompt string
    """
    return """Now verify the migration is complete:

1. Run maven_verify(clean=True) to ensure everything compiles and tests pass
2. If successful, provide FINAL ANSWER confirming success
3. If there are remaining issues, explain what they are

This is the final verification step. Please confirm the migration status."""


__all__ = [
    "CODEACT_SYSTEM_PROMPT",
    "get_error_recovery_prompt",
    "get_migration_prompt",
    "get_verification_prompt",
]
