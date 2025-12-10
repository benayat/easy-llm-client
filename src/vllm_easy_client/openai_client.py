"""OpenAI-compatible API client for remote LLM inference."""

import logging
import time
import json
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

from openai import OpenAI

from vllm_easy_client.base import BaseLLMClient, SamplingConfig


@dataclass
class OpenAIConfig:
    """Configuration for OpenAI-compatible API client.
    
    Attributes:
        api_key: API key for authentication
        base_url: Base URL for the API endpoint
        enable_retry: Enable retry with exponential backoff for transient errors
        max_retries: Maximum retry attempts per request
        initial_retry_delay: Initial delay in seconds for retry backoff
        max_retry_delay: Maximum delay in seconds for retry backoff
    """
    api_key: str
    base_url: str = "https://api.openai.com/v1/"
    enable_retry: bool = True
    max_retries: int = 5
    initial_retry_delay: float = 1.0
    max_retry_delay: float = 60.0


class OpenAIClient(BaseLLMClient):
    """OpenAI-compatible API client for LLM inference.
    
    This client works with any OpenAI-compatible API endpoint, including:
    - OpenAI API (api.openai.com)
    - OpenRouter (openrouter.ai)
    - DeepSeek API
    - Anthropic API
    - Google Gemini API
    - Local vLLM servers with OpenAI API
    
    Features:
    - Automatic retry with exponential backoff for transient errors
    - Resume from checkpoint (saves results to file periodically)
    - Graceful handling of quota exhaustion
    - Provider-specific parameter handling
    
    Example:
        >>> from vllm_easy_client import OpenAIClient, OpenAIConfig, SamplingConfig
        >>> 
        >>> config = OpenAIConfig(
        ...     api_key="your-api-key",
        ...     base_url="https://api.openai.com/v1/",
        ...     enable_retry=True,
        ...     max_retries=5,
        ... )
        >>> 
        >>> client = OpenAIClient("gpt-4", config)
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
        ...     SamplingConfig(temperature=0.7, max_tokens=100),
        ...     output_path="results.json"  # Auto-saves for resume
        ... )
    """

    def __init__(
        self,
        model_name: str,
        config: OpenAIConfig,
    ):
        """Initialize the OpenAI client.
        
        Args:
            model_name: Model identifier for the API
            config: OpenAI API configuration
        """
        super().__init__(model_name)
        self.config = config
        self.client = OpenAI(api_key=config.api_key, base_url=config.base_url)
        logging.info(f"OpenAIClient initialized for model={self.model_name}")

    def _load_existing_results(self, output_path: Optional[str]) -> List[Dict[str, Any]]:
        """Load existing results from output file to resume from where we left off.
        
        Args:
            output_path: Path to output file
            
        Returns:
            List of existing results, or empty list if file doesn't exist
        """
        if not output_path:
            return []

        out_file = Path(output_path)
        if not out_file.exists():
            return []

        try:
            with out_file.open("r", encoding="utf-8") as f:
                data = json.load(f)

            if isinstance(data, list):
                logging.info(f"Resuming: loaded {len(data)} existing results from output file")
                return data
            else:
                logging.warning("Output file exists but has unexpected structure. Starting fresh.")
                return []
        except Exception as e:
            logging.warning(f"Could not load existing results: {e}. Starting fresh.")
            return []

    def _save_results(self, output_path: Optional[str], results: List[Dict[str, Any]]):
        """Save results to output file (acts as checkpoint for resume).
        
        Args:
            output_path: Path to output file
            results: List of results to save
        """
        if not output_path:
            return

        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        try:
            with out_file.open("w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            logging.info(f"Saved {len(results)} results")
        except Exception as e:
            logging.warning(f"Failed to save results: {e}")

    def _is_quota_error(self, error: Exception) -> bool:
        """Check if error is a quota/rate limit error that should stop processing.
        
        Args:
            error: Exception to check
            
        Returns:
            True if error indicates quota exhaustion
        """
        error_str = str(error).lower()
        # Gemini quota errors
        if "quota" in error_str or "resource_exhausted" in error_str:
            return True
        # OpenAI rate limit errors that indicate daily quota
        if "insufficient_quota" in error_str or "billing" in error_str:
            return True
        return False

    def _is_retryable_error(self, error: Exception) -> bool:
        """Check if error is retryable (temporary issue).
        
        Args:
            error: Exception to check
            
        Returns:
            True if error is retryable
        """
        error_str = str(error).lower()
        # Rate limit errors (temporary)
        if "rate_limit" in error_str or "429" in error_str:
            return True
        # Server errors (temporary)
        if "500" in error_str or "502" in error_str or "503" in error_str or "504" in error_str:
            return True
        # Timeout errors
        if "timeout" in error_str or "timed out" in error_str:
            return True
        return False

    def run_batch(
        self,
        prompts: List[Dict[str, Any]],
        sampling_params: SamplingConfig,
        output_field: str = "output",
        output_path: Optional[str] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """Process a batch of prompts and return results with metadata.
        
        Features:
        - Resume from existing output file (no separate checkpoint needed)
        - Exponential backoff retry for transient errors
        - Graceful stop on quota exhaustion
        - Filters out [ERROR] responses from final output
        
        When sampling_params.n > 1, returns a list of responses in the output_field.
        
        Args:
            prompts: List of prompts, each containing:
                - "messages": Chat-formatted messages list
                - "metadata": Optional metadata dict (should include "qid", "variant", "seed")
            sampling_params: Sampling configuration
            output_field: Field name for the output in results
            output_path: Path to save results (enables resume functionality)
            **kwargs: Additional parameters (unused)
            
        Returns:
            List of result dicts containing metadata and generated output
        """
        # Load existing results to resume
        results = self._load_existing_results(output_path)

        # Build set of completed (qid, variant, seed) tuples
        completed = set()
        for r in results:
            key = (r.get("question_id"), r.get("variant"), r.get("seed"))
            completed.add(key)

        quota_exhausted = False

        for idx, prompt in enumerate(prompts):
            # Check if this prompt already completed
            meta = prompt.get("metadata", {})
            key = (meta.get("qid"), meta.get("variant"), sampling_params.seed)
            if key in completed:
                continue

            if quota_exhausted:
                logging.warning("Skipping remaining prompts due to quota exhaustion")
                break

            retry_count = 0
            success = False

            while retry_count <= self.config.max_retries and not success:
                try:
                    messages = prompt["messages"]

                    # Build API call parameters
                    api_params = {
                        "model": self.model_name,
                        "messages": messages,
                        "temperature": sampling_params.temperature,
                        "n": sampling_params.n,
                    }

                    # OpenAI uses max_completion_tokens, other providers use max_tokens
                    if "api.openai.com" in self.config.base_url:
                        api_params["max_completion_tokens"] = sampling_params.max_tokens
                        api_params["reasoning_effort"] = "none"
                    else:
                        api_params["max_tokens"] = sampling_params.max_tokens

                    # Add seed if provided (DeepSeek and Google don't support it, so skip)
                    if sampling_params.seed is not None and not (
                        "deepseek.com" in self.config.base_url or "google" in self.config.base_url
                    ):
                        api_params["seed"] = sampling_params.seed

                    # DeepSeek-specific: disable thinking mode
                    if "deepseek.com" in self.config.base_url:
                        api_params["extra_body"] = {"thinking": {"type": "disabled"}}

                    if "anthropic.com" not in self.config.base_url:
                        api_params["top_p"] = sampling_params.top_p

                    response = self.client.chat.completions.create(**api_params)

                    # Handle n > 1: return list of responses
                    if sampling_params.n > 1:
                        outputs = [choice.message.content.strip() for choice in response.choices]
                        results.append({
                            **prompt.get("metadata", {}),
                            output_field: outputs,
                        })
                    else:
                        output = response.choices[0].message.content.strip()
                        results.append({
                            **prompt.get("metadata", {}),
                            output_field: output,
                        })

                    # Mark as completed
                    completed.add(key)
                    success = True

                    # Save results periodically (every 10 successful requests)
                    if len(results) % 10 == 0:
                        self._save_results(output_path, results)

                    # Log progress
                    if len(results) % 10 == 0:
                        logging.info(f"Progress: {len(results)} prompts completed")

                except Exception as e:
                    error_msg = str(e)

                    # Check if quota exhausted (should stop)
                    if self._is_quota_error(e):
                        logging.error(f"Quota exhausted: {error_msg}")
                        logging.error(f"Processed {len(results)}/{len(prompts)} prompts before quota exhaustion")
                        logging.error("Results saved. Rerun same command to resume.")
                        quota_exhausted = True
                        self._save_results(output_path, results)
                        break

                    # Check if retryable
                    if self.config.enable_retry and self._is_retryable_error(e) and retry_count < self.config.max_retries:
                        retry_count += 1
                        delay = min(
                            self.config.initial_retry_delay * (2 ** (retry_count - 1)),
                            self.config.max_retry_delay
                        )
                        logging.warning(f"Retryable error (attempt {retry_count}/{self.config.max_retries}): {error_msg}")
                        logging.warning(f"Retrying in {delay:.1f} seconds...")
                        time.sleep(delay)
                        continue
                    else:
                        # Non-retryable error or max retries exceeded - log but don't add to results
                        logging.error(f"Failed after {retry_count} retries: {error_msg}")
                        # Mark as completed to avoid infinite retries on resume
                        completed.add(key)
                        break

        # Final save
        self._save_results(output_path, results)

        # Filter out any [ERROR] responses that might have slipped through
        filtered_results = []
        for r in results:
            output = r.get(output_field, "")
            if isinstance(output, list):
                # For n > 1, filter out error strings
                clean_outputs = [o for o in output if not str(o).startswith("[ERROR]")]
                if clean_outputs:
                    r[output_field] = clean_outputs
                    filtered_results.append(r)
            else:
                # For n = 1, skip error responses
                if not str(output).startswith("[ERROR]"):
                    filtered_results.append(r)

        logging.info(f"Completed: {len(filtered_results)}/{len(prompts)} prompts successfully processed")
        if quota_exhausted:
            logging.warning("Stopped due to quota exhaustion. Resume with checkpoint to continue.")

        return filtered_results

    def delete_client(self):
        """Delete the OpenAI client."""
        logging.info("Deleting OpenAI client")
        self.client = None
        logging.info("OpenAI client deleted")

    def reset_client_to_another_model(self, model_name: str):
        """Reset the client to use a different model.
        
        Args:
            model_name: New model identifier
        """
        logging.info(f"Resetting OpenAI client to model {model_name}")
        self.model_name = model_name
        logging.info(f"OpenAI client reset to model: {self.model_name}")

