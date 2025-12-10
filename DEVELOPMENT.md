# Development Guide

This guide helps you set up a development environment and contribute to vllm-efficient-client.

## Project Structure

```
vllm_efficient_client/
├── src/                          # Source code
│   └── vllm_efficient_client/
│       ├── __init__.py           # Package exports
│       ├── base.py               # Base classes and interfaces
│       ├── vllm_client.py        # vLLM offline inference
│       └── openai_client.py      # OpenAI API client
├── examples/                     # Usage examples
│   ├── example_vllm.py
│   └── example_openai.py
├── tests/                        # Test suite (to be created)
├── docs/                         # Documentation (to be created)
├── pyproject.toml                # Package configuration
├── README.md                     # User documentation
├── PUBLISHING.md                 # Publishing guide
├── CHANGELOG.md                  # Version history
├── LICENSE                       # MIT License
└── .gitignore                    # Git ignore rules
```

## Setup Development Environment

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/vllm-efficient-client.git
cd vllm-efficient-client
```

### 2. Create Virtual Environment

Using venv:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

Using conda:
```bash
conda create -n vllm-client python=3.10
conda activate vllm-client
```

### 3. Install in Development Mode

```bash
# Install with all dependencies (for development)
pip install -e .[all,dev]
```

This installs:
- Core package in editable mode (`-e`)
- All optional dependencies (`all`)
- Development tools (`dev`)

## Development Workflow

### Running Examples

Test vLLM client (requires GPU):
```bash
python examples/example_vllm.py
```

Test OpenAI client (requires API key):
```bash
export OPENAI_API_KEY="your-key"
python examples/example_openai.py
```

### Code Style

We use:
- **Black** for code formatting
- **Ruff** for linting
- **MyPy** for type checking

Format code:
```bash
black src/ examples/
```

Lint code:
```bash
ruff check src/ examples/
```

Type check:
```bash
mypy src/
```

Auto-fix linting issues:
```bash
ruff check --fix src/ examples/
```

### Testing

Create tests in the `tests/` directory:

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=vllm_easy_client

# Run specific test file
pytest tests/test_vllm_client.py
```

### Documentation

Build documentation (once docs are set up):
```bash
cd docs
make html
```

## Adding New Features

### 1. Create a Feature Branch

```bash
git checkout -b feature/my-new-feature
```

### 2. Implement Your Feature

- Add code to appropriate module in `src/vllm_efficient_client/`
- Follow existing code style and patterns
- Add type hints to all functions
- Add docstrings (Google style)

### 3. Add Tests

Create test file in `tests/`:

```python
# tests/test_my_feature.py
import pytest
from vllm_easy_client import MyNewFeature


def test_my_feature():
    feature = MyNewFeature()
    assert feature.do_something() == expected_result
```

### 4. Update Documentation

- Add usage examples to README.md
- Update CHANGELOG.md
- Add example script if needed

### 5. Run Quality Checks

```bash
# Format
black src/ tests/

# Lint
ruff check src/ tests/

# Type check
mypy src/

# Test
pytest
```

### 6. Commit Changes

```bash
git add .
git commit -m "Add feature: description of what it does"
```

### 7. Push and Create Pull Request

```bash
git push origin feature/my-new-feature
```

Then create a pull request on GitHub.

## Code Guidelines

### Docstring Format (Google Style)

```python
def example_function(param1: str, param2: int = 0) -> bool:
    """Short description of what the function does.
    
    Longer description if needed. Can span multiple lines
    and include details about the implementation.
    
    Args:
        param1: Description of param1
        param2: Description of param2 (default: 0)
        
    Returns:
        Description of return value
        
    Raises:
        ValueError: When input is invalid
        
    Example:
        >>> result = example_function("test", 5)
        >>> print(result)
        True
    """
    pass
```

### Type Hints

Always use type hints:
```python
from typing import List, Dict, Any, Optional

def process_batch(
    items: List[Dict[str, Any]], 
    config: Optional[Config] = None
) -> List[str]:
    """Process a batch of items."""
    pass
```

### Error Handling

Be specific with exceptions:
```python
def load_model(path: str) -> Model:
    """Load model from path."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found at: {path}")
    
    try:
        model = Model.load(path)
    except Exception as e:
        raise RuntimeError(f"Failed to load model: {e}") from e
    
    return model
```

### Logging

Use the logging module:
```python
import logging

logger = logging.getLogger(__name__)

def process_data(data):
    """Process data with logging."""
    logger.info("Starting data processing")
    logger.debug(f"Processing {len(data)} items")
    
    try:
        result = do_processing(data)
        logger.info("Processing completed successfully")
        return result
    except Exception as e:
        logger.error(f"Processing failed: {e}", exc_info=True)
        raise
```

## Project Architecture

### Base Interface Pattern

All clients inherit from `BaseLLMClient`:

```python
class BaseLLMClient(ABC):
    """Abstract base class for all LLM clients."""
    
    @abstractmethod
    def run_batch(self, prompts, sampling_params, **kwargs):
        """All clients must implement batch processing."""
        pass
```

This ensures consistent API across different backends.

### Configuration Pattern

Each client has a corresponding config dataclass:

```python
@dataclass
class ClientConfig:
    """Configuration for client."""
    param1: str
    param2: int = 0
    
    def validate(self):
        """Validate configuration."""
        if self.param2 < 0:
            raise ValueError("param2 must be non-negative")
```

### Prompt Format

Standard prompt format:
```python
{
    "messages": [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello!"}
    ],
    "metadata": {
        "qid": 1,
        "variant": "base",
        # ... any other metadata
    }
}
```

## Release Process

### 1. Update Version

Edit `pyproject.toml`:
```toml
version = "0.2.0"  # Increment according to semantic versioning
```

### 2. Update Changelog

Add entry to `CHANGELOG.md`:
```markdown
## [0.2.0] - 2025-12-15

### Added
- New feature X
- Support for Y

### Fixed
- Bug in Z
```

### 3. Commit and Tag

```bash
git add .
git commit -m "Release v0.2.0"
git tag -a v0.2.0 -m "Version 0.2.0"
git push origin main --tags
```

### 4. Build and Publish

```bash
rm -rf dist/ build/
python -m build
python -m twine upload dist/*
```

See [PUBLISHING.md](PUBLISHING.md) for detailed publishing guide.

## Common Development Tasks

### Adding a New Client Backend

1. Create new file: `src/vllm_efficient_client/new_backend_client.py`
2. Inherit from `BaseLLMClient`
3. Implement all abstract methods
4. Add config dataclass
5. Export in `__init__.py`
6. Add tests
7. Update documentation

### Adding Optional Dependencies

Edit `pyproject.toml`:
```toml
[project.optional-dependencies]
new-backend = [
    "new-package>=1.0.0",
]
```

### Supporting New Model Providers

For OpenAI client, add provider-specific logic:
```python
def _get_api_params(self, messages, sampling_params):
    """Build API parameters for specific provider."""
    params = {...}
    
    if "new-provider.com" in self.config.base_url:
        # Provider-specific adjustments
        params["special_param"] = value
    
    return params
```

## Troubleshooting

### Import Errors

If imports fail after installation:
```bash
pip uninstall vllm-efficient-client
pip install -e .
```

### CUDA Out of Memory (vLLM)

Reduce resource allocation in `VLLMResourceConfig`:
```python
config.gpu_memory_utilization = 0.7  # Lower from 0.9
config.max_num_seqs = 64  # Reduce batch size
```

### Type Checking Issues

Generate type stubs for external libraries:
```bash
stubgen -p vllm -o stubs/
```

## Getting Help

- 📧 Email: your.email@example.com
- 💬 GitHub Discussions: [Link]
- 🐛 Issues: [GitHub Issues]
- 📖 Documentation: [Link]

## Resources

- [Python Packaging Guide](https://packaging.python.org/)
- [Type Hints PEP 484](https://www.python.org/dev/peps/pep-0484/)
- [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html)
- [Semantic Versioning](https://semver.org/)
- [Keep a Changelog](https://keepachangelog.com/)

