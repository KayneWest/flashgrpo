"""
Test Triton kernels directly.
"""

import pytest
import torch
import triton
from flashgrpo.kernels.forward_kernels import reduce_chunk_online_lse, finalize_grpo_1d


class TestTritonKernels:
    """Test Triton kernels for GRPO computation."""
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_reduce_chunk_online_lse_basic(self, device):
        """Test basic functionality of the LSE reduction kernel."""
        N, C, V = 64, 256, 1000
        
        # Create test data
        logits = torch.randn(N, C, device=device, dtype=torch.bfloat16)
        m = torch.full((N,), -float('inf'), device=device, dtype=torch.float32)
        s = torch.zeros(N, device=device, dtype=torch.float32)
        z = torch.zeros(N, device=device, dtype=torch.float32)
        y = torch.randint(0, C, (N,), device=device, dtype=torch.int32)
        
        # Run kernel
        grid = lambda META: (triton.cdiv(N, META['BLOCK_M']),)
        reduce_chunk_online_lse[grid](
            logits, m, s, z, y, logits,  # dummy bias pointer
            0, N, C,  # V0=0, N=N, C=C
            logits.stride(0), logits.stride(1),
            0,  # bias stride (no bias)
            0.0,  # no softcap
            HAS_BIAS=False,
        )
        
        # Check outputs
        assert torch.isfinite(m).all()
        assert torch.isfinite(s).all() 
        assert torch.isfinite(z).all()
        assert (s > 0).all()  # Should have positive sum
        assert (m > -float('inf')).all()  # Should have updated maximums
        
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_reduce_chunk_online_lse_with_bias(self, device):
        """Test LSE reduction kernel with bias terms."""
        N, C, V = 32, 128, 500
        
        # Create test data
        logits = torch.randn(N, C, device=device, dtype=torch.bfloat16)
        m = torch.full((N,), -float('inf'), device=device, dtype=torch.float32)
        s = torch.zeros(N, device=device, dtype=torch.float32)
        z = torch.zeros(N, device=device, dtype=torch.float32)
        y = torch.randint(0, C, (N,), device=device, dtype=torch.int32)
        bias = torch.randn(V, device=device, dtype=torch.float32) * 0.1
        
        # Run kernel with bias
        grid = lambda META: (triton.cdiv(N, META['BLOCK_M']),)
        reduce_chunk_online_lse[grid](
            logits, m, s, z, y, bias,
            0, N, C,
            logits.stride(0), logits.stride(1),
            bias.stride(0),
            0.0,  # no softcap
            HAS_BIAS=True,
        )
        
        # Check outputs are still valid
        assert torch.isfinite(m).all()
        assert torch.isfinite(s).all()
        assert torch.isfinite(z).all()
        
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_reduce_chunk_online_lse_with_softcap(self, device):
        """Test LSE reduction kernel with softcapping."""
        N, C = 48, 192
        
        # Create test data with potentially large values
        logits = torch.randn(N, C, device=device, dtype=torch.bfloat16) * 5.0
        m = torch.full((N,), -float('inf'), device=device, dtype=torch.float32)
        s = torch.zeros(N, device=device, dtype=torch.float32)
        z = torch.zeros(N, device=device, dtype=torch.float32)
        y = torch.randint(0, C, (N,), device=device, dtype=torch.int32)
        
        # Run with softcap
        softcap_val = 2.0
        grid = lambda META: (triton.cdiv(N, META['BLOCK_M']),)
        reduce_chunk_online_lse[grid](
            logits, m, s, z, y, logits,  # dummy bias
            0, N, C,
            logits.stride(0), logits.stride(1),
            0,  # no bias
            softcap_val,
            HAS_BIAS=False,
        )
        
        # Check softcap was applied (z should be bounded)
        assert torch.isfinite(z).all()
        assert (torch.abs(z) <= softcap_val * 1.1).all()  # Allow slight numerical error
        
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_finalize_grpo_1d_basic(self, device):
        """Test basic GRPO finalization kernel."""
        N = 128
        
        # Create test data
        m = torch.randn(N, device=device, dtype=torch.float32) - 5.0  # Reasonable LSE max
        s = torch.rand(N, device=device, dtype=torch.float32) + 1.0   # Positive sums
        z = torch.randn(N, device=device, dtype=torch.float32) - 6.0  # Target logprobs
        old = torch.randn(N, device=device, dtype=torch.float32) - 6.0  # Old logprobs
        adv = torch.randn(N, device=device, dtype=torch.float32) * 0.5  # Advantages
        out = torch.zeros(N, device=device, dtype=torch.float32)
        
        # Run kernel
        grid = lambda META: (triton.cdiv(N, META['BLOCK']),)
        finalize_grpo_1d[grid](
            m, s, z, old, adv, out,
            N,
            0.2, 0.2,  # epsilon_low, epsilon_high
            0.0, False,  # no delta clipping
        )
        
        # Check outputs
        assert torch.isfinite(out).all()
        # GRPO loss should be reasonable magnitude
        assert (torch.abs(out) < 100.0).all()  # Not too extreme
        
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_finalize_grpo_1d_with_delta(self, device):
        """Test GRPO finalization with delta clipping."""
        N = 64
        
        # Create test data
        m = torch.randn(N, device=device, dtype=torch.float32) - 5.0
        s = torch.rand(N, device=device, dtype=torch.float32) + 1.0
        z = torch.randn(N, device=device, dtype=torch.float32) - 6.0
        old = torch.randn(N, device=device, dtype=torch.float32) - 6.0
        adv = torch.randn(N, device=device, dtype=torch.float32) * 0.5
        out = torch.zeros(N, device=device, dtype=torch.float32)
        
        # Run with delta clipping
        delta_val = 2.0
        grid = lambda META: (triton.cdiv(N, META['BLOCK']),)
        finalize_grpo_1d[grid](
            m, s, z, old, adv, out,
            N,
            0.1, 0.1,  # tight epsilon bounds
            delta_val, True,  # use delta clipping
        )
        
        # Check outputs are finite
        assert torch.isfinite(out).all()
        
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_kernel_consistency_across_runs(self, device):
        """Test that kernels give consistent results across runs."""
        N, C = 32, 64
        
        # Create deterministic test data
        torch.manual_seed(42)
        logits = torch.randn(N, C, device=device, dtype=torch.bfloat16)
        y = torch.randint(0, C, (N,), device=device, dtype=torch.int32)
        
        results = []
        for _ in range(3):  # Run 3 times
            m = torch.full((N,), -float('inf'), device=device, dtype=torch.float32)
            s = torch.zeros(N, device=device, dtype=torch.float32)
            z = torch.zeros(N, device=device, dtype=torch.float32)
            
            grid = lambda META: (triton.cdiv(N, META['BLOCK_M']),)
            reduce_chunk_online_lse[grid](
                logits, m, s, z, y, logits,
                0, N, C,
                logits.stride(0), logits.stride(1),
                0, 0.0, HAS_BIAS=False,
            )
            
            results.append((m.clone(), s.clone(), z.clone()))
        
        # All runs should give identical results (deterministic kernel)
        for i in range(1, 3):
            assert torch.allclose(results[0][0], results[i][0], atol=1e-6)
            assert torch.allclose(results[0][1], results[i][1], atol=1e-6)
            assert torch.allclose(results[0][2], results[i][2], atol=1e-6)
            
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_kernel_edge_cases(self, device):
        """Test kernels with edge case inputs."""
        # Very small problem
        N, C = 1, 1
        
        logits = torch.ones(N, C, device=device, dtype=torch.bfloat16)
        m = torch.full((N,), -float('inf'), device=device, dtype=torch.float32)
        s = torch.zeros(N, device=device, dtype=torch.float32)
        z = torch.zeros(N, device=device, dtype=torch.float32)
        y = torch.zeros(N, device=device, dtype=torch.int32)
        
        # Should not crash
        grid = lambda META: (triton.cdiv(N, META['BLOCK_M']),)
        reduce_chunk_online_lse[grid](
            logits, m, s, z, y, logits,
            0, N, C,
            logits.stride(0), logits.stride(1),
            0, 0.0, HAS_BIAS=False,
        )
        
        assert torch.isfinite(m).all()
        assert torch.isfinite(s).all()
        assert torch.isfinite(z).all()


if __name__ == "__main__":
    pytest.main([__file__])
