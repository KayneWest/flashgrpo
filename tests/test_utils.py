"""
Test utilities and helper functions.
"""

import pytest
import torch
from flashgrpo.utils.memory import choose_chunk_size, estimate_memory_usage
from flashgrpo.utils.benchmark import benchmark_cublas_triton_streamed_packed


class TestMemoryUtils:
    """Test memory management utilities."""
    
    def test_choose_chunk_size_basic(self):
        """Test basic chunk size selection."""
        # Small problem
        chunk = choose_chunk_size(N_rows=100, V=10000, dtype_bytes=2, max_temp_mb=128)
        assert 128 <= chunk <= 10000
        assert chunk % 128 == 0  # Should be aligned
        
        # Large vocabulary
        chunk = choose_chunk_size(N_rows=1000, V=100000, dtype_bytes=2, max_temp_mb=512)
        assert 128 <= chunk <= 100000
        assert chunk % 128 == 0
        
    def test_choose_chunk_size_memory_constraint(self):
        """Test chunk size respects memory constraints."""
        # Very tight memory constraint
        chunk = choose_chunk_size(N_rows=1000, V=50000, dtype_bytes=2, max_temp_mb=10)
        expected_max = int(10 * 1024 * 1024 * 0.9) // (1000 * 2)  # Available bytes / (rows * bytes_per_elem)
        expected_max = (expected_max // 128) * 128  # Aligned
        assert chunk <= max(512, expected_max)  # At least minimum chunk size
        
    def test_choose_chunk_size_edge_cases(self):
        """Test edge cases for chunk size selection."""
        # Zero rows (shouldn't crash)
        chunk = choose_chunk_size(N_rows=0, V=10000, dtype_bytes=2)
        assert chunk > 0
        
        # Very small vocabulary
        chunk = choose_chunk_size(N_rows=100, V=256, dtype_bytes=2)
        assert chunk <= 256
        
        # Very large vocabulary
        chunk = choose_chunk_size(N_rows=100, V=1000000, dtype_bytes=2)
        assert chunk <= 65536  # Should be capped
        
    def test_estimate_memory_usage(self):
        """Test memory usage estimation."""
        B, T, K, V = 2, 128, 1024, 32000
        
        estimates = estimate_memory_usage(B, T, K, V, dtype_bytes=2)
        
        # Check all required keys are present
        required_keys = [
            'hidden_states', 'weight_matrix', 'targets_and_masks',
            'packed_hidden', 'lse_state', 'ping_pong_buffers',
            'grad_hidden', 'grad_weight', 'forward_peak', 'backward_peak'
        ]
        for key in required_keys:
            assert key in estimates
            assert estimates[key] >= 0
        
        # Check relationships
        assert estimates['forward_peak'] >= estimates['hidden_states']
        assert estimates['backward_peak'] >= estimates['forward_peak']
        assert estimates['grad_hidden'] == estimates['hidden_states']
        assert estimates['grad_weight'] == estimates['weight_matrix']
        
    def test_estimate_memory_usage_scaling(self):
        """Test that memory estimates scale properly."""
        base_est = estimate_memory_usage(2, 128, 1024, 32000, dtype_bytes=2)
        
        # Double batch size should roughly double memory
        double_batch_est = estimate_memory_usage(4, 128, 1024, 32000, dtype_bytes=2)
        assert double_batch_est['hidden_states'] > base_est['hidden_states'] * 1.8
        assert double_batch_est['hidden_states'] < base_est['hidden_states'] * 2.2
        
        # Double sequence length should roughly double memory
        double_seq_est = estimate_memory_usage(2, 256, 1024, 32000, dtype_bytes=2)
        assert double_seq_est['hidden_states'] > base_est['hidden_states'] * 1.8
        assert double_seq_est['hidden_states'] < base_est['hidden_states'] * 2.2
        
    def test_estimate_memory_usage_dtypes(self):
        """Test memory estimates for different data types."""
        B, T, K, V = 2, 128, 1024, 32000
        
        # BF16/FP16 (2 bytes)
        est_bf16 = estimate_memory_usage(B, T, K, V, dtype_bytes=2)
        
        # FP32 (4 bytes)
        est_fp32 = estimate_memory_usage(B, T, K, V, dtype_bytes=4)
        
        # FP32 should use roughly 2x memory for tensor storage
        assert est_fp32['hidden_states'] > est_bf16['hidden_states'] * 1.9
        assert est_fp32['hidden_states'] < est_bf16['hidden_states'] * 2.1
        
        assert est_fp32['weight_matrix'] > est_bf16['weight_matrix'] * 1.9
        assert est_fp32['weight_matrix'] < est_bf16['weight_matrix'] * 2.1


class TestBenchmarkUtils:
    """Test benchmarking utilities."""
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_benchmark_function_basic(self, device):
        """Test basic benchmarking functionality."""
        B, T, K, V = 2, 32, 128, 1000
        
        # Create test tensors
        H = torch.randn(B, T, K, device=device, dtype=torch.bfloat16)
        W = torch.randn(V, K, device=device, dtype=torch.bfloat16)
        input_ids = torch.randint(0, V, (B, T), device=device)
        old_logps = torch.randn(B, T, device=device, dtype=torch.float32) * 0.5 - 5.0
        completion_mask = torch.ones(B, T, device=device, dtype=torch.float32)
        advantages = torch.randn(B, device=device, dtype=torch.float32)
        
        # Run benchmark with small number of trials
        avg_time, result = benchmark_cublas_triton_streamed_packed(
            H, W, input_ids, old_logps, completion_mask, advantages,
            num_trials=3  # Small for testing
        )
        
        # Check outputs
        assert isinstance(avg_time, float)
        assert avg_time > 0.0  # Should take some time
        assert avg_time < 1.0  # But not too long for small problem
        assert torch.isfinite(result).all()
        assert result.dim() == 0  # Scalar result
        
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA") 
    def test_benchmark_with_bias(self, device):
        """Test benchmarking with bias terms."""
        B, T, K, V = 2, 24, 64, 500
        
        # Create test tensors
        H = torch.randn(B, T, K, device=device, dtype=torch.bfloat16)
        W = torch.randn(V, K, device=device, dtype=torch.bfloat16)
        input_ids = torch.randint(0, V, (B, T), device=device)
        old_logps = torch.randn(B, T, device=device, dtype=torch.float32) * 0.5 - 5.0
        completion_mask = torch.ones(B, T, device=device, dtype=torch.float32)
        advantages = torch.randn(B, device=device, dtype=torch.float32)
        bias = torch.randn(V, device=device, dtype=torch.float32) * 0.1
        
        # Run benchmark with bias
        avg_time, result = benchmark_cublas_triton_streamed_packed(
            H, W, input_ids, old_logps, completion_mask, advantages,
            bias=bias, num_trials=2
        )
        
        # Should complete successfully
        assert isinstance(avg_time, float)
        assert avg_time > 0.0
        assert torch.isfinite(result).all()
        

if __name__ == "__main__":
    pytest.main([__file__])
