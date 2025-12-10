"""vLLM-based offline inference client for local GPU inference."""

import logging
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer
from vllm import SamplingParams, LLM, TokensPrompt

from vllm_easy_client.base import BaseLLMClient, SamplingConfig


@dataclass
class VLLMResourceConfig:
    """Configuration for vLLM engine resources.
    
    Attributes:
        gpu_memory_utilization: Fraction of GPU memory to use (0.0-1.0)
        max_model_len: Maximum sequence length
        max_num_seqs: Maximum number of sequences per iteration
        max_num_batched_tokens: Maximum number of tokens in a batch
        block_size: Token block size for paged attention
        tensor_parallel_size: Number of GPUs for tensor parallelism
        dtype: Data type for model weights (e.g., "float16", "bfloat16")
        trust_remote_code: Whether to trust remote code from model hub
        disable_log_stats: Disable vLLM stats logging
        max_parallel_loading_workers: Number of workers for parallel model loading
        enable_prefix_caching: Enable KV cache prefix caching
        enforce_eager: Disable CUDA graphs (use eager execution)
        use_transformers: Use transformers implementation instead of vLLM's
    """
    gpu_memory_utilization: float
    max_model_len: int
    max_num_seqs: int
    max_num_batched_tokens: int
    block_size: int
    tensor_parallel_size: int
    dtype: str
    trust_remote_code: bool
    disable_log_stats: bool
    max_parallel_loading_workers: Optional[int] = None
    enable_prefix_caching: bool = True
    enforce_eager: bool = False
    use_transformers: bool = False

    def scale_for_model_size(self, model_size_b: float):
        """Scale config parameters for a given model size (in billions) to fit within VRAM.
        
        Based on a 3B baseline model.
        
        Args:
            model_size_b: Model size in billions of parameters
            
        Raises:
            ValueError: If model_size_b is not positive
        """
        if model_size_b <= 0:
            raise ValueError("Model size must be positive.")
        scale_factor = 3 / model_size_b
        print(f"scale_factor: {scale_factor} for model size {model_size_b}B")
        self.gpu_memory_utilization = 0.9
        self.max_num_seqs = int(128 * scale_factor)
        self.max_num_batched_tokens = int(65536 * scale_factor)

    def to_vllm_config(self) -> Dict[str, Any]:
        """Convert to a configuration dictionary for vLLM engine.
        
        Returns:
            Dictionary of vLLM configuration parameters
        """
        return {
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "max_model_len": self.max_model_len,
            "max_num_seqs": self.max_num_seqs,
            "max_num_batched_tokens": self.max_num_batched_tokens,
            "block_size": self.block_size,
            "tensor_parallel_size": self.tensor_parallel_size,
            "dtype": self.dtype,
            "trust_remote_code": self.trust_remote_code,
            "disable_log_stats": self.disable_log_stats,
            "max_parallel_loading_workers": self.max_parallel_loading_workers,
            "enable_prefix_caching": self.enable_prefix_caching,
            "enforce_eager": self.enforce_eager,
            "model_impl": "transformers" if self.use_transformers else "vllm",
        }


class VLLMClient(BaseLLMClient):
    """vLLM-based client for efficient offline LLM inference.
    
    This client uses vLLM for high-throughput batch inference on local GPUs.
    It pre-tokenizes chat-style prompts using HuggingFace tokenizer with
    chat templates, then feeds token IDs directly to vLLM for generation.
    
    Example:
        >>> from vllm_easy_client import VLLMClient, VLLMResourceConfig, SamplingConfig
        >>> 
        >>> config = VLLMResourceConfig(
        ...     gpu_memory_utilization=0.9,
        ...     max_model_len=4096,
        ...     max_num_seqs=128,
        ...     max_num_batched_tokens=65536,
        ...     block_size=16,
        ...     tensor_parallel_size=1,
        ...     dtype="bfloat16",
        ...     trust_remote_code=True,
        ...     disable_log_stats=True,
        ... )
        >>> 
        >>> client = VLLMClient("meta-llama/Llama-3.2-3B-Instruct", config)
        >>> 
        >>> prompts = [
        ...     {
        ...         "messages": [{"role": "user", "content": "Hello!"}],
        ...         "metadata": {"id": 1}
        ...     }
        ... ]
        >>> 
        >>> results = client.run_batch(
        ...     prompts,
        ...     SamplingConfig(temperature=0.7, max_tokens=100)
        ... )
    """

    def __init__(
        self,
        model_name: str,
        config: VLLMResourceConfig,
    ):
        """Initialize the vLLM client.
        
        Args:
            model_name: HuggingFace model name or local path
            config: vLLM resource configuration
        """
        super().__init__(model_name)
        self.config = config

        # vLLM engine
        self.llm = LLM(self.model_name, **config.to_vllm_config())

        # HF tokenizer for chat templates + tokenization
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
            trust_remote_code=self.config.trust_remote_code,
        )

        logging.info(f"VLLMClient initialized for model={self.model_name}")

    def _messages_to_text(self, messages: List[Dict[str, str]]) -> str:
        """Convert chat messages to text using the model's chat template.
        
        Args:
            messages: List of chat messages with "role" and "content"
            
        Returns:
            Formatted text string ready for tokenization
        """
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def _batch_tokenize_messages(self, prompts: List[Dict[str, Any]]) -> list[TokensPrompt]:
        """Pre-tokenize a batch of prompts with HuggingFace fast tokenizer.
        
        Args:
            prompts: List of prompts, each with "messages" and optional "metadata"
            
        Returns:
            List of TokensPrompt objects for vLLM
        """
        # Build chat-formatted texts
        messages_list = [p["messages"] for p in prompts]
        texts = [
            self._messages_to_text(msgs)
            for msgs in tqdm(messages_list, desc="Building chat texts")
        ]

        # Batched tokenization (HF fast tokenizer does internal parallelism)
        enc = self.tokenizer(
            texts,
            padding=False,
            truncation=False,
            add_special_tokens=False,  # chat_template already added special tokens
            return_attention_mask=False,
        )
        return [
            TokensPrompt(prompt_token_ids=ids)
            for ids in enc["input_ids"]
        ]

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
            **kwargs: Additional parameters (unused for vLLM)
            
        Returns:
            List of result dicts containing metadata and generated output
        """
        params = SamplingParams(
            temperature=sampling_params.temperature,
            top_p=sampling_params.top_p,
            max_tokens=sampling_params.max_tokens,
        )
        try:
            # Pre-tokenize to token IDs and feed directly
            tokenized_prompts = self._batch_tokenize_messages(prompts)
            outputs = self.llm.generate(
                prompts=tokenized_prompts,
                sampling_params=params,
                use_tqdm=True,
            )

            return [
                {
                    **prompts[i].get("metadata", {}),
                    output_field: outputs[i].outputs[0].text.strip(),
                }
                for i in range(len(outputs))
            ]
        except Exception as e:
            logging.exception("Error in run_batch")
            return [
                {
                    **prompts[i].get("metadata", {}),
                    output_field: f"[ERROR] {str(e)}",
                }
                for i in range(len(prompts))
            ]

    def delete_client(self):
        """Delete the vLLM client and clear CUDA cache."""
        logging.info("Deleting vLLM client and clearing CUDA cache")
        del self.llm
        torch.cuda.empty_cache()
        logging.info("vLLM client deleted and CUDA cache cleared")

    def reset_client_to_another_model(self, model_name: str):
        """Reset the client to use a different model with the same config.
        
        Args:
            model_name: New model name or path
        """
        logging.info(f"Resetting vLLM model to {model_name}")
        self.model_name = model_name
        self.delete_client()

        # Recreate vLLM engine
        self.llm = LLM(self.model_name, **self.config.to_vllm_config())

        # Recreate tokenizer for the new model
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            use_fast=True,
            trust_remote_code=self.config.trust_remote_code,
        )

        logging.info(f"vLLM client reset to model: {self.model_name}")

