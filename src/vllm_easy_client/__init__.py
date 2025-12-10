"""
vLLM Easy Client - A unified interface for LLM inference.

This package provides efficient clients for both:
- vLLM offline inference (local GPU)
- OpenAI-compatible API endpoints
"""

__version__ = "0.1.0"

from vllm_easy_client.base import BaseLLMClient, SamplingConfig
from vllm_easy_client.vllm_client import VLLMClient, VLLMResourceConfig
from vllm_easy_client.openai_client import OpenAIClient, OpenAIConfig

__all__ = [
    "BaseLLMClient",
    "SamplingConfig",
    "VLLMClient",
    "VLLMResourceConfig",
    "OpenAIClient",
    "OpenAIConfig",
]

