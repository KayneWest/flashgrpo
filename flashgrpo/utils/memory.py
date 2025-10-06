"""
Memory management utilities for FlashGRPO.

This module provides functions for efficient memory usage during GRPO computation,
including automatic chunk size selection for vocabulary streaming.
"""


def choose_chunk_size(N_rows: int, V: int, dtype_bytes: int, max_temp_mb: int = 768) -> int:
    """
    Automatically choose optimal chunk size for vocabulary streaming.
    
    This function calculates the optimal chunk size for processing the vocabulary
    in chunks to fit within memory constraints while maintaining good performance.
    
    Args:
        N_rows: Number of valid rows (packed tokens)
        V: Vocabulary size
        dtype_bytes: Number of bytes per element (2 for bf16/fp16, 4 for fp32)
        max_temp_mb: Maximum temporary memory budget in MB
        
    Returns:
        Optimal chunk size aligned to 128 for memory coalescing
        
    Example:
        >>> chunk_size = choose_chunk_size(1024, 32000, 2, 512)  # bf16, 512MB budget
        >>> print(f"Using chunk size: {chunk_size}")
        Using chunk size: 32000
    """
    # Keep a comfortable temporary buffer budget, align to 128 for coalescing.
    max_bytes = int(max_temp_mb * 1024 * 1024 * 0.9)  # Use 90% of budget for safety
    
    # Calculate theoretical chunk size based on memory constraint
    # Each chunk needs N_rows * chunk_size * dtype_bytes bytes
    if N_rows == 0:
        return min(V, 32768)  # Reasonable default
    
    theoretical_chunk = max_bytes // (N_rows * dtype_bytes)
    
    # Ensure at least 512 columns per chunk for efficiency
    chunk = max(512, theoretical_chunk)
    
    # Align to 128 for memory coalescing
    chunk = (chunk // 128) * 128

    # Keep 128-alignment even after capping by V
    # Cap by vocabulary size and reasonable maximum, but keep 128-alignment
    v_aligned = (V // 128) * 128
    capped    = min(chunk, v_aligned, 65536)
    # Ensure a sane lower bound; small vocabs still get at least one aligned tile.
    return max(128, capped)


def estimate_memory_usage(B: int, T: int, K: int, V: int, 
                         dtype_bytes: int = 2, 
                         chunk_size: int | None = None) -> dict:
    """
    Estimate memory usage for GRPO computation.
    
    Args:
        B: Batch size
        T: Sequence length
        K: Hidden dimension
        V: Vocabulary size
        dtype_bytes: Bytes per element (2 for bf16/fp16, 4 for fp32)
        chunk_size: Chunk size for streaming (auto-calculated if None)
        
    Returns:
        Dictionary with memory usage estimates in MB
    """
    # Estimate number of valid tokens (assume 50% completion mask coverage)
    N_est = int(B * T * 0.5)
    
    if chunk_size is None:
        chunk_size = choose_chunk_size(N_est, V, dtype_bytes)
    
    estimates = {}
    
    # Input tensors
    estimates['hidden_states'] = (B * T * K * dtype_bytes) / (1024**2)
    estimates['weight_matrix'] = (V * K * dtype_bytes) / (1024**2)
    estimates['targets_and_masks'] = (B * T * 4 * 3) / (1024**2)  # int32/float32
    
    # Packed tensors (estimated)
    estimates['packed_hidden'] = (N_est * K * dtype_bytes) / (1024**2)
    estimates['lse_state'] = (N_est * 4 * 3) / (1024**2)  # m, s, z in fp32
    
    # Temporary buffers
    estimates['ping_pong_buffers'] = (N_est * chunk_size * dtype_bytes * 2) / (1024**2)
    
    # Gradients (during backward)
    estimates['grad_hidden'] = estimates['hidden_states']
    estimates['grad_weight'] = estimates['weight_matrix'] 
    
    # Total estimates
    estimates['forward_peak'] = (
        estimates['hidden_states'] + estimates['weight_matrix'] + 
        estimates['targets_and_masks'] + estimates['packed_hidden'] +
        estimates['lse_state'] + estimates['ping_pong_buffers']
    )
    
    estimates['backward_peak'] = (
        estimates['forward_peak'] + estimates['grad_hidden'] + estimates['grad_weight']
    )
    
    return estimates


def print_memory_report(B: int, T: int, K: int, V: int, 
                       dtype_bytes: int = 2,
                       chunk_size: int | None = None):
    """
    Print a detailed memory usage report.
    
    Args:
        B: Batch size
        T: Sequence length  
        K: Hidden dimension
        V: Vocabulary size
        dtype_bytes: Bytes per element
        chunk_size: Chunk size for streaming
    """
    estimates = estimate_memory_usage(B, T, K, V, dtype_bytes, chunk_size)
    
    print("=" * 60)
    print("FlashGRPO Memory Usage Estimate")
    print("=" * 60)
    print(f"Configuration: B={B}, T={T}, K={K}, V={V}")
    print(f"Data type: {'bf16/fp16' if dtype_bytes == 2 else 'fp32'}")
    if chunk_size:
        print(f"Chunk size: {chunk_size}")
    print()
    
    print("Input Tensors:")
    print(f"  Hidden states: {estimates['hidden_states']:.1f} MB")
    print(f"  Weight matrix: {estimates['weight_matrix']:.1f} MB") 
    print(f"  Targets/masks: {estimates['targets_and_masks']:.1f} MB")
    print()
    
    print("Working Memory:")
    print(f"  Packed hidden: {estimates['packed_hidden']:.1f} MB")
    print(f"  LSE state: {estimates['lse_state']:.1f} MB")
    print(f"  Temp buffers: {estimates['ping_pong_buffers']:.1f} MB")
    print()
    
    print("Gradient Memory:")
    print(f"  Hidden grads: {estimates['grad_hidden']:.1f} MB")
    print(f"  Weight grads: {estimates['grad_weight']:.1f} MB")
    print()
    
    print("Peak Usage:")
    print(f"  Forward pass: {estimates['forward_peak']:.1f} MB")
    print(f"  Backward pass: {estimates['backward_peak']:.1f} MB")
    print("=" * 60)
