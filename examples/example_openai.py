"""
Example usage of OpenAIClient for API-based inference.

This script demonstrates:
- Configuration for different API providers
- Batch inference with automatic retry
- Resume functionality with checkpoints
- Multiple completions per prompt
"""

import logging
import os
from vllm_easy_client import OpenAIClient, OpenAIConfig, SamplingConfig

# Setup logging
logging.basicConfig(level=logging.INFO)

def example_basic():
    """Basic example with OpenAI API."""
    print("="*80)
    print("Example 1: Basic OpenAI API Usage")
    print("="*80)
    
    # Configure OpenAI client
    config = OpenAIConfig(
        api_key=os.getenv("OPENAI_API_KEY", "your-api-key"),
        base_url="https://api.openai.com/v1/",
        enable_retry=True,
        max_retries=3,
    )
    
    # Initialize client
    client = OpenAIClient("gpt-3.5-turbo", config)
    
    # Prepare prompts
    prompts = [
        {
            "messages": [
                {"role": "user", "content": "What is the capital of France?"}
            ],
            "metadata": {"qid": 1, "variant": "base"}
        },
        {
            "messages": [
                {"role": "user", "content": "Explain quantum entanglement briefly."}
            ],
            "metadata": {"qid": 2, "variant": "base"}
        },
    ]
    
    # Run inference with checkpoint
    results = client.run_batch(
        prompts,
        SamplingConfig(temperature=0.7, max_tokens=100),
        output_path="results_openai.json"
    )
    
    # Display results
    for result in results:
        print(f"\nQuestion ID: {result['qid']}")
        print(f"Output: {result['output']}")


def example_openrouter():
    """Example using OpenRouter for multiple model access."""
    print("\n" + "="*80)
    print("Example 2: OpenRouter API Usage")
    print("="*80)
    
    # Configure OpenRouter client
    config = OpenAIConfig(
        api_key=os.getenv("OPENROUTER_API_KEY", "your-api-key"),
        base_url="https://openrouter.ai/api/v1/",
        enable_retry=True,
        max_retries=5,
    )
    
    # Initialize with a specific model
    client = OpenAIClient("anthropic/claude-3-haiku", config)
    
    prompts = [
        {
            "messages": [
                {"role": "user", "content": "Write a short poem about AI."}
            ],
            "metadata": {"qid": 1, "variant": "creative"}
        },
    ]
    
    results = client.run_batch(
        prompts,
        SamplingConfig(temperature=0.8, max_tokens=200),
        output_path="results_openrouter.json"
    )
    
    for result in results:
        print(f"\nOutput: {result['output']}")


def example_multiple_completions():
    """Example generating multiple completions per prompt."""
    print("\n" + "="*80)
    print("Example 3: Multiple Completions (n > 1)")
    print("="*80)
    
    config = OpenAIConfig(
        api_key=os.getenv("OPENAI_API_KEY", "your-api-key"),
        base_url="https://api.openai.com/v1/",
    )
    
    client = OpenAIClient("gpt-3.5-turbo", config)
    
    prompts = [
        {
            "messages": [
                {"role": "user", "content": "Suggest a creative name for a coffee shop."}
            ],
            "metadata": {"qid": 1, "variant": "base"}
        },
    ]
    
    # Generate 5 different completions
    results = client.run_batch(
        prompts,
        SamplingConfig(temperature=0.9, max_tokens=50, n=5),
        output_path="results_multiple.json"
    )
    
    for result in results:
        print(f"\nGenerated {len(result['output'])} suggestions:")
        for i, suggestion in enumerate(result['output'], 1):
            print(f"  {i}. {suggestion}")


def example_resume():
    """Example demonstrating resume functionality."""
    print("\n" + "="*80)
    print("Example 4: Resume from Checkpoint")
    print("="*80)
    print("Note: If this script is interrupted, simply run it again.")
    print("It will resume from where it left off.")
    
    config = OpenAIConfig(
        api_key=os.getenv("OPENAI_API_KEY", "your-api-key"),
        base_url="https://api.openai.com/v1/",
    )
    
    client = OpenAIClient("gpt-3.5-turbo", config)
    
    # Create a larger batch
    prompts = [
        {
            "messages": [
                {"role": "user", "content": f"Count to {i}."}
            ],
            "metadata": {"qid": i, "variant": "base", "seed": 42}
        }
        for i in range(1, 11)
    ]
    
    # Run with checkpoint - if interrupted, rerun to resume
    results = client.run_batch(
        prompts,
        SamplingConfig(temperature=0.0, max_tokens=50, seed=42),
        output_path="results_resume.json"
    )
    
    print(f"\nCompleted {len(results)} out of {len(prompts)} prompts")


if __name__ == "__main__":
    # Run examples (comment out ones you don't want to run)
    
    # Example 1: Basic usage
    # example_basic()
    
    # Example 2: OpenRouter
    # example_openrouter()
    
    # Example 3: Multiple completions
    # example_multiple_completions()
    
    # Example 4: Resume functionality
    # example_resume()
    
    print("\n" + "="*80)
    print("Note: Uncomment the examples you want to run in the main block.")
    print("Make sure to set your API keys as environment variables:")
    print("  export OPENAI_API_KEY='your-key'")
    print("  export OPENROUTER_API_KEY='your-key'")
    print("="*80)

