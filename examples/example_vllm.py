"""
Example usage of VLLMClient for offline inference.

This script demonstrates:
- Basic configuration and initialization
- Batch inference with chat templates
- Resource scaling for different model sizes
- Model switching
"""

import logging
from vllm_easy_client import VLLMClient, VLLMResourceConfig, SamplingConfig

# Setup logging
logging.basicConfig(level=logging.INFO)

def main():
    # Configure vLLM resources
    config = VLLMResourceConfig(
        gpu_memory_utilization=0.9,
        max_model_len=4096,
        max_num_seqs=128,
        max_num_batched_tokens=65536,
        block_size=16,
        tensor_parallel_size=1,  # Use 1 GPU
        dtype="bfloat16",
        trust_remote_code=True,
        disable_log_stats=True,
        enable_prefix_caching=True,
    )
    
    # Optional: Auto-scale for a 3B parameter model
    config.scale_for_model_size(3)
    
    # Initialize client with a small instruction-tuned model
    print("Initializing vLLM client...")
    client = VLLMClient("meta-llama/Llama-3.2-3B-Instruct", config)
    
    # Prepare a batch of prompts
    prompts = [
        {
            "messages": [
                {"role": "user", "content": "What is the capital of France?"}
            ],
            "metadata": {"id": 1, "category": "geography"}
        },
        {
            "messages": [
                {"role": "user", "content": "Explain quantum computing in simple terms."}
            ],
            "metadata": {"id": 2, "category": "science"}
        },
        {
            "messages": [
                {"role": "user", "content": "Write a haiku about programming."}
            ],
            "metadata": {"id": 3, "category": "creative"}
        },
    ]
    
    # Run inference with specific sampling parameters
    print("\nRunning batch inference...")
    results = client.run_batch(
        prompts,
        SamplingConfig(
            temperature=0.7,
            top_p=0.9,
            max_tokens=150
        )
    )
    
    # Display results
    print("\n" + "="*80)
    print("RESULTS")
    print("="*80)
    for result in results:
        print(f"\nID: {result['id']}")
        print(f"Category: {result['category']}")
        print(f"Output: {result['output']}")
        print("-"*80)
    
    # Clean up
    print("\nCleaning up...")
    client.delete_client()
    print("Done!")

if __name__ == "__main__":
    main()

