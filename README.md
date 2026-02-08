# FreshBrew

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: EUPL-1.2](https://img.shields.io/badge/License-EUPL--1.2-green.svg)](https://spdx.org/licenses/EUPL-1.2.html)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Ruff](https://img.shields.io/badge/linting-ruff-orange.svg)](https://github.com/astral-sh/ruff)

**FreshBrew** is a production-grade benchmark for evaluating AI agent capabilities on real-world Java code migration tasks. It provides a curated dataset of Maven-based Java repositories and a comprehensive evaluation framework for assessing agent performance on JDK 8 → 17/21 migrations.

## Key Features

- **Seven-Stage Dataset Curation** - Quality-filtered Java repositories from GitHub
- **Multi-Model Support** - Gemini, GPT-4, DeepSeek, Qwen, and more
- **CodeAct Agent Framework** - Thought-action-observation loop implementation
- **Comprehensive Metrics** - Pass@1, PassGate, coverage preservation, cost tracking
- **Statistical Analysis** - Fisher's exact test, Wilson CI, effect size computation
- **Publication-Ready Figures** - Matplotlib/seaborn visualizations

## Installation

### From PyPI (Recommended)

```bash
pip install freshbrew
```

### From Source

```bash
git clone https://github.com/olaflaitinen/freshbrew.git
cd freshbrew
pip install -e ".[dev]"
```

## Quick Start

### 1. Configure Environment

Set up API keys and JDK paths:

```bash
export GITHUB_TOKEN="ghp_..."
export GOOGLE_API_KEY="..."
export JAVA8_HOME="/path/to/jdk8"
export JAVA17_HOME="/path/to/jdk17"
```

### 2. Curate Dataset

```bash
freshbrew curate --output dataset.jsonl --max-repos 100
```

### 3. Run Evaluation

```bash
freshbrew evaluate \
    --dataset dataset.jsonl \
    --model gemini-2.5-flash \
    --target-jdk 17 \
    --output results.json
```

### 4. Generate Report

```bash
freshbrew analyze \
    --results results.json \
    --output report.md \
    --figures figures/
```

## Python API

```python
from freshbrew.agent import CodeActAgent
from freshbrew.config import get_model_config
from freshbrew.evaluation import Evaluator

# Create agent
config = get_model_config("gemini-2.5-flash")
agent = CodeActAgent(model_config=config)

# Run single migration
result = agent.run(
    repository_path="/path/to/repo",
    target_jdk=17,
    max_steps=100,
)

print(f"Success: {result.success}")
print(f"Steps: {result.steps_taken}")
print(f"Cost: ${result.cost_usd:.4f}")
```

## Supported Models

| Model | Provider | Input Price | Output Price |
|-------|----------|-------------|--------------|
| gemini-2.5-flash | Google | $0.15/M | $0.60/M |
| gemini-2.5-pro | Google | $1.25/M | $10.00/M |
| gpt-4o | OpenAI | $5.00/M | $15.00/M |
| o3-mini | OpenAI | $1.10/M | $4.40/M |
| deepseek-r1 | Together | $3.00/M | $15.00/M |
| qwen-2.5-72b | Together | $0.90/M | $0.90/M |

## Metrics

### Primary Metrics

- **Pass@1**: Single-attempt success rate (build + tests pass)
- **PassGate**: Coverage-aware pass rate (≤5pp coverage drop)
- **Cost/Success**: Total cost divided by successful migrations

### Evaluation Protocol

1. Baseline verification on JDK 8
2. Agent-driven migration with tool access
3. Post-migration verification on target JDK
4. Coverage comparison against baseline

## Project Structure

```
freshbrew/
├── agent/           # CodeAct agent framework
│   ├── base.py      # Abstract agent interface
│   ├── codeact.py   # CodeAct implementation
│   ├── models.py    # LLM backends
│   ├── prompts.py   # Prompt templates
│   └── tools.py     # Tool definitions
├── analysis/        # Statistical analysis & visualization
├── config/          # Configuration management
├── dataset/         # Dataset curation pipeline
├── evaluation/      # Evaluation orchestration
├── utils/           # Utilities (logging, db, validation)
└── cli.py           # Command-line interface
```

## Configuration

FreshBrew uses YAML configuration files in `freshbrew/config/`:

- `models.yaml` - Model configurations and pricing
- `evaluation.yaml` - Evaluation protocol parameters
- `dataset.yaml` - Dataset curation settings

Environment variables can override configuration values:

```bash
export FRESHBREW_LOG_LEVEL=DEBUG
export FRESHBREW_DATA_DIR=/custom/data/path
```

## Development

### Setup

```bash
pip install -e ".[dev]"
pre-commit install
```

### Testing

```bash
pytest tests/ --cov=freshbrew --cov-report=term-missing
```

### Linting

```bash
ruff check freshbrew/
black freshbrew/
mypy freshbrew/
```

## Citation

If you use FreshBrew in your research, please cite:

```bibtex
@misc{freshbrew2026,
  title={FreshBrew: A Benchmark for Evaluating AI Agent Capabilities on Real-World Java Migration Tasks},
  author={Imanov, Olaf Yunus Laitinen},
  year={2026},
  publisher={GitHub},
  url={https://github.com/olaflaitinen/freshbrew}
}
```

## License

This project is licensed under the European Union Public License 1.2 (EUPL-1.2). See [LICENSE](LICENSE) for details.

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## Acknowledgments

- Google DeepMind for research support
- The open source Java community
