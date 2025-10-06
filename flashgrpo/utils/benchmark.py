"""
Benchmarking utilities for FlashGRPO.

This module provides functions for benchmarking GRPO performance
and comparing different configurations.
"""

import time
import torch


def benchmark_cublas_triton_streamed_packed(
    H, W, input_ids, old_logps, completion_mask, advantages,
    num_trials=100, temperature=1.0, epsilon_low=0.2, epsilon_high=0.2, delta=None,
    softcap=None, chunk_size=None, max_temp_mb=768, bias=None
):
    """
    Benchmark the cuBLAS + Triton GRPO implementation.
    
    Args:
        H: Hidden states [B, T, K]
        W: Weight matrix [V, K]
        input_ids: Target token IDs [B, T]
        old_logps: Old policy log probabilities [B, T]
        completion_mask: Completion mask [B, T]
        advantages: Advantages [B]
        num_trials: Number of benchmark iterations
        temperature: Temperature scaling
        epsilon_low: Lower epsilon for GRPO clipping
        epsilon_high: Upper epsilon for GRPO clipping
        delta: Optional delta parameter
        softcap: Optional softcap
        chunk_size: Chunk size for streaming
        max_temp_mb: Max temporary memory in MB
        bias: Optional bias terms
        
    Returns:
        Tuple of (average_time_seconds, final_result)
    """
    # Import inside function to avoid circular imports
    from ..ops.functional import cublas_triton_streamed_selective_logp_grpo_packed
    
    # Warmup runs to ensure CUDA kernels are compiled
    print("Warming up kernels...")
    for _ in range(5):
        _ = cublas_triton_streamed_selective_logp_grpo_packed(
            H, W, input_ids, old_logps, completion_mask, advantages,
            bias=bias, temperature=temperature, epsilon_low=epsilon_low,
            epsilon_high=epsilon_high, delta=delta, softcap=softcap,
            chunk_size=chunk_size, max_temp_mb=max_temp_mb,
        )
    torch.cuda.synchronize()
    
    # Actual benchmark
    print(f"Running {num_trials} benchmark trials...")
    t0 = time.time()
    result = None
    for i in range(num_trials):
        result = cublas_triton_streamed_selective_logp_grpo_packed(
            H, W, input_ids, old_logps, completion_mask, advantages,
            bias=bias, temperature=temperature, epsilon_low=epsilon_low,
            epsilon_high=epsilon_high, delta=delta, softcap=softcap,
            chunk_size=chunk_size, max_temp_mb=max_temp_mb,
        )
        if (i + 1) % 10 == 0:
            print(f"  Completed {i + 1}/{num_trials} trials")
            
    torch.cuda.synchronize()
    avg_time = (time.time() - t0) / num_trials
    
    return avg_time, result


def run_performance_comparison(
    B=4, T=512, K=4096, V=32000, 
    num_trials=50,
    chunk_sizes=None,
    dtype=torch.bfloat16,
    device="cuda"
):
    """
    Run a comprehensive performance comparison across different configurations.
    
    Args:
        B: Batch size
        T: Sequence length  
        K: Hidden dimension
        V: Vocabulary size
        num_trials: Number of trials per configuration
        chunk_sizes: List of chunk sizes to test (auto if None)
        dtype: Data type for tensors
        device: Device to run on
        
    Returns:
        Dictionary with benchmark results
    """
    print("=" * 80)
    print("FlashGRPO Performance Comparison")
    print("=" * 80)
    print(f"Configuration: B={B}, T={T}, K={K}, V={V}")
    print(f"Data type: {dtype}, Device: {device}")
    print(f"Trials per config: {num_trials}")
    print()
    
    # Generate test data
    H = torch.randn(B, T, K, dtype=dtype, device=device)
    W = torch.randn(V, K, dtype=dtype, device=device) 
    input_ids = torch.randint(0, V, (B, T), device=device)
    old_logps = torch.randn(B, T, dtype=torch.float32, device=device) * 0.1
    completion_mask = torch.ones(B, T, dtype=torch.float32, device=device)
    # Mask out first half of sequence (padding)
    completion_mask[:, :T//2] = 0.0
    advantages = torch.randn(B, dtype=torch.float32, device=device)
    
    # Default chunk sizes to test
    if chunk_sizes is None:
        chunk_sizes = [None, 1024, 2048, 4096, 8192, 16384]
    
    results = {}
    
    print("Testing configurations:")
    print("-" * 60)
    print(f"{'Chunk Size':<12} {'Time (ms)':<12} {'Throughput':<15} {'Loss':<12}")
    print("-" * 60)
    
    for chunk_size in chunk_sizes:
        try:
            avg_time, loss = benchmark_cublas_triton_streamed_packed(
                H, W, input_ids, old_logps, completion_mask, advantages,
                num_trials=num_trials, chunk_size=chunk_size
            )
            
            # Calculate throughput metrics
            valid_tokens = completion_mask.sum().item()
            tokens_per_sec = valid_tokens / avg_time
            
            chunk_str = "Auto" if chunk_size is None else str(chunk_size)
            print(f"{chunk_str:<12} {avg_time*1000:<12.2f} {tokens_per_sec:<15.0f} {loss.item():<12.6f}")
            
            results[chunk_size] = {
                'time_seconds': avg_time,
                'time_ms': avg_time * 1000,
                'tokens_per_second': tokens_per_sec,
                'loss': loss.item()
            }
            
        except Exception as e:
            print(f"{chunk_str:<12} ERROR: {str(e)[:30]}...")
            results[chunk_size] = {'error': str(e)}
    
    print("-" * 60)
    
    # Find best configuration
    valid_results = {k: v for k, v in results.items() if 'error' not in v}
    if valid_results:
        best_config = min(valid_results.keys(), key=lambda k: valid_results[k]['time_seconds'])
        best_time = valid_results[best_config]['time_ms']
        print(f"Best configuration: Chunk size {best_config} ({best_time:.2f} ms)")
    
    print("=" * 80)
    return results


def profile_memory_usage(B=2, T=256, K=2048, V=16000, dtype=torch.bfloat16):
    """
    Profile memory usage during GRPO computation.
    
    Args:
        B: Batch size
        T: Sequence length
        K: Hidden dimension
        V: Vocabulary size
        dtype: Data type
        
    Returns:
        Dictionary with memory usage statistics
    """
    if not torch.cuda.is_available():
        print("CUDA not available, skipping memory profiling")
        return {}
    
    device = "cuda"
    print("=" * 60)
    print("FlashGRPO Memory Profiling")
    print("=" * 60)
    print(f"Configuration: B={B}, T={T}, K={K}, V={V}, dtype={dtype}")
    print()
    
    # Reset memory stats
    torch.cuda.reset_peak_memory_stats(device)
    initial_memory = torch.cuda.memory_allocated(device) / (1024**2)
    
    # Generate test data
    H = torch.randn(B, T, K, dtype=dtype, device=device)
    W = torch.randn(V, K, dtype=dtype, device=device)
    input_ids = torch.randint(0, V, (B, T), device=device)
    old_logps = torch.randn(B, T, dtype=torch.float32, device=device) * 0.1
    completion_mask = torch.ones(B, T, dtype=torch.float32, device=device)
    completion_mask[:, :T//2] = 0.0  # Mask first half
    advantages = torch.randn(B, dtype=torch.float32, device=device)
    
    data_memory = torch.cuda.memory_allocated(device) / (1024**2)
    
    # Import inside function to avoid circular imports
    from ..ops.functional import cublas_triton_streamed_selective_logp_grpo_packed
    
    # Run GRPO computation
    loss = cublas_triton_streamed_selective_logp_grpo_packed(
        H, W, input_ids, old_logps, completion_mask, advantages
    )
    
    peak_memory = torch.cuda.max_memory_allocated(device) / (1024**2)
    final_memory = torch.cuda.memory_allocated(device) / (1024**2)
    
    stats = {
        'initial_memory_mb': initial_memory,
        'data_memory_mb': data_memory,
        'peak_memory_mb': peak_memory,
        'final_memory_mb': final_memory,
        'data_overhead_mb': data_memory - initial_memory,
        'computation_overhead_mb': peak_memory - data_memory,
        'total_overhead_mb': peak_memory - initial_memory,
        'loss_value': loss.item()
    }
    
    print(f"Initial memory: {initial_memory:.1f} MB")
    print(f"After data load: {data_memory:.1f} MB (+{data_memory - initial_memory:.1f} MB)")
    print(f"Peak during computation: {peak_memory:.1f} MB (+{peak_memory - data_memory:.1f} MB)")
    print(f"Final memory: {final_memory:.1f} MB")
    print(f"Total overhead: {peak_memory - initial_memory:.1f} MB")
    print(f"Loss value: {loss.item():.6f}")
    print("=" * 60)
    
    return stats
