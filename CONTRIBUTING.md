# Contributing to FreshBrew

Thank you for your interest in contributing to FreshBrew! This document provides guidelines and information for contributors.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Making Changes](#making-changes)
- [Pull Request Process](#pull-request-process)
- [Style Guidelines](#style-guidelines)
- [Testing](#testing)
- [Documentation](#documentation)

## Code of Conduct

This project adheres to a Code of Conduct that all contributors are expected to follow. Please read [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) before contributing.

## Getting Started

### Prerequisites

- Python 3.10 or higher
- Git
- Maven (for running integration tests)
- JDK 8, 17, and 21 (for full evaluation testing)

### Fork and Clone

1. Fork the repository on GitHub
2. Clone your fork locally:
   ```bash
   git clone https://github.com/YOUR_USERNAME/freshbrew.git
   cd freshbrew
   ```
3. Add the upstream remote:
   ```bash
   git remote add upstream https://github.com/olaflaitinen/freshbrew.git
   ```

## Development Setup

### Install Dependencies

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install in development mode with all dependencies
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install
```

### Configure Environment

Set up required environment variables:

```bash
export GITHUB_TOKEN="ghp_..."
export GOOGLE_API_KEY="..."
export JAVA8_HOME="/path/to/jdk8"
export JAVA17_HOME="/path/to/jdk17"
export JAVA21_HOME="/path/to/jdk21"
```

## Making Changes

### Branch Naming

Use descriptive branch names:
- `feature/add-new-model-support`
- `fix/coverage-calculation-bug`
- `docs/update-api-reference`
- `refactor/improve-maven-utils`

### Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <description>

[optional body]

[optional footer(s)]
```

Types:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation only
- `style`: Code style (formatting, semicolons, etc.)
- `refactor`: Code change that neither fixes a bug nor adds a feature
- `test`: Adding or modifying tests
- `chore`: Maintenance tasks

Example:
```
feat(agent): add support for Claude 3 models

Added TogetherLLM backend with Claude 3 Opus and Sonnet support.
Updated model configuration with pricing information.

Closes #42
```

## Pull Request Process

1. **Update your fork**:
   ```bash
   git fetch upstream
   git rebase upstream/main
   ```

2. **Create a feature branch**:
   ```bash
   git checkout -b feature/my-feature
   ```

3. **Make your changes** and commit them

4. **Run tests and linting**:
   ```bash
   pytest tests/
   ruff check freshbrew/
   black --check freshbrew/
   mypy freshbrew/
   ```

5. **Push your branch**:
   ```bash
   git push origin feature/my-feature
   ```

6. **Open a Pull Request** on GitHub

### PR Requirements

- [ ] All tests pass
- [ ] Code is formatted with Black
- [ ] Linting passes (Ruff, MyPy)
- [ ] New code has test coverage ≥80%
- [ ] Documentation is updated
- [ ] Commit messages follow conventions

## Style Guidelines

### Python Style

We use:
- **Black** for code formatting (line length: 100)
- **Ruff** for linting
- **MyPy** for type checking (strict mode)

Configuration is in `pyproject.toml`.

### Type Hints

All functions must have complete type hints:

```python
def calculate_coverage(
    covered_lines: int,
    total_lines: int,
) -> float:
    """Calculate coverage percentage.

    Args:
        covered_lines: Number of covered lines
        total_lines: Total number of lines

    Returns:
        Coverage as a percentage (0-100)
    """
    if total_lines == 0:
        return 0.0
    return (covered_lines / total_lines) * 100
```

### Docstrings

Use Google-style docstrings:

```python
def function_name(arg1: str, arg2: int) -> bool:
    """Short description of function.

    Longer description if needed. Can span multiple lines.

    Args:
        arg1: Description of arg1
        arg2: Description of arg2

    Returns:
        Description of return value

    Raises:
        ValueError: When something is wrong

    Example:
        >>> function_name("test", 42)
        True
    """
```

## Testing

### Running Tests

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=freshbrew --cov-report=term-missing

# Run specific test file
pytest tests/test_maven_utils.py

# Run specific test
pytest tests/test_maven_utils.py::test_parse_surefire_report
```

### Writing Tests

- Place tests in `tests/` directory
- Mirror the package structure
- Use meaningful test names
- Include both positive and negative test cases
- Mock external dependencies (GitHub API, LLMs)

Example:

```python
import pytest
from freshbrew.dataset.coverage import parse_jacoco_report

def test_parse_jacoco_report_valid():
    """Test parsing a valid JaCoCo XML report."""
    report = parse_jacoco_report("tests/fixtures/jacoco.xml")
    assert report.line_coverage_percent > 0
    assert len(report.packages) > 0

def test_parse_jacoco_report_missing_file():
    """Test error handling for missing file."""
    with pytest.raises(FileNotFoundError):
        parse_jacoco_report("nonexistent.xml")
```

## Documentation

### Updating Documentation

- Update docstrings when changing function signatures
- Update README.md for user-facing changes
- Add examples for new features

### Building Documentation

```bash
# Install docs dependencies
pip install -e ".[docs]"

# Build HTML documentation
cd docs
make html
```

## Questions?

- Open an issue for bugs or feature requests
- Discussions for questions and ideas

Thank you for contributing to FreshBrew!
