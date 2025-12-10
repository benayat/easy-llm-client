"""Base classes and interfaces for LLM clients."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Dict, Any, Optional


@dataclass
class SamplingConfig:
    """Sampling configuration for text generation.

    Attributes:
        temperature: Controls randomness (0.0 = deterministic, higher = more random)
        top_p: Nucleus sampling threshold
        max_tokens: Maximum number of tokens to generate
        n: Number of completions to generate (for OpenAI client)
        seed: Random seed for reproducibility (optional)
    """
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 2
    n: int = 1
    seed: Optional[int] = None


class BaseLLMClient(ABC):
    """Abstract base class for LLM clients.

    This defines a common interface that all LLM clients should implement,
    whether they use vLLM, OpenAI API, or other backends.
    """

    def __init__(self, model_name: str, **config):
        """Initialize the LLM client.

        Args:
            model_name: The name or path of the model to use
            **config: Backend-specific configuration options
        """
        self.model_name = model_name

    @abstractmethod
    def run_batch(
        self,
        prompts: List[Dict[str, Any]],
        sampling_params: SamplingConfig,
        output_field: str = "output",
        **kwargs
    ) -> List[Dict[str, Any]]:
        """Process a batch of prompts and return results with metadata.

        Args:
            prompts: List of prompts, each containing:
                - "messages": Chat-formatted messages list
                - "metadata": Optional metadata dict
            sampling_params: Sampling configuration
            output_field: Field name for the output in results
            **kwargs: Additional backend-specific parameters

        Returns:
            List of result dicts containing metadata and generated output
        """
        pass

    @abstractmethod
    def delete_client(self):
        """Clean up client resources."""
        pass

    @abstractmethod
    def reset_client_to_another_model(self, model_name: str):
        """Reset the client to use a different model.

        Args:
            model_name: New model name or path
        """
        pass

