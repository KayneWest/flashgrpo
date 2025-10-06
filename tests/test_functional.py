"""
Test functional GRPO operations.
"""

import pytest
import torch
from flashgrpo.ops.functional import cublas_triton_streamed_selective_logp_grpo_packed


@pytest.fixture
def sample_data(device):
    """Create sample data for testing."""
    B, T, K, V = 2, 32, 128, 1000
    
    data = {
        'H': torch.randn(B, T, K, device=device, dtype=torch.bfloat16),
        'W': torch.randn(V, K, device=device, dtype=torch.bfloat16),
        'y': torch.randint(0, V, (B, T), device=device),
        'old_logps': torch.randn(B, T, device=device, dtype=torch.float32) * 0.5 - 5.0,
        'cm': torch.ones(B, T, device=device, dtype=torch.float32),
        'adv': torch.randn(B, device=device, dtype=torch.float32),
        'bias': torch.randn(V, device=device, dtype=torch.float32),
    }
    
    return data, (B, T, K, V)


class TestFunctionalGRPO:
    """Test functional GRPO implementation."""
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_basic_forward(self, sample_data):
        """Test basic forward pass."""
        data, (B, T, K, V) = sample_data
        
        loss = cublas_triton_streamed_selective_logp_grpo_packed(
            data['H'], data['W'], data['y'], data['old_logps'], data['cm'], data['adv']
        )
        
        # Check output properties
        assert loss.dim() == 0  # Scalar
        assert torch.isfinite(loss).all()
        assert loss.dtype == torch.float32
        
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_with_bias(self, sample_data):
        """Test forward pass with bias terms."""
        data, (B, T, K, V) = sample_data
        
        loss_without_bias = cublas_triton_streamed_selective_logp_grpo_packed(
            data['H'], data['W'], data['y'], data['old_logps'], data['cm'], data['adv']
        )
        
        loss_with_bias = cublas_triton_streamed_selective_logp_grpo_packed(
            data['H'], data['W'], data['y'], data['old_logps'], data['cm'], data['adv'],
            bias=data['bias']
        )
        
        # With bias should give different result
        assert not torch.allclose(loss_without_bias, loss_with_bias, atol=1e-6)
        assert torch.isfinite(loss_with_bias).all()
        
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_temperature_scaling(self, sample_data):
        """Test temperature scaling effects."""
        data, (B, T, K, V) = sample_data
        
        loss_temp1 = cublas_triton_streamed_selective_logp_grpo_packed(
            data['H'], data['W'], data['y'], data['old_logps'], data['cm'], data['adv'],
            temperature=1.0
        )
        
        loss_temp05 = cublas_triton_streamed_selective_logp_grpo_packed(
            data['H'], data['W'], data['y'], data['old_logps'], data['cm'], data['adv'],
            temperature=0.5
        )
        
        # Different temperatures should give different results
        assert not torch.allclose(loss_temp1, loss_temp05, atol=1e-6)
        assert torch.isfinite(loss_temp05).all()
        
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_epsilon_clipping(self, sample_data):
        """Test epsilon clipping parameters."""
        data, (B, T, K, V) = sample_data
        
        loss_standard = cublas_triton_streamed_selective_logp_grpo_packed(
            data['H'], data['W'], data['y'], data['old_logps'], data['cm'], data['adv'],
            epsilon_low=0.2, epsilon_high=0.2
        )
        
        loss_tight = cublas_triton_streamed_selective_logp_grpo_packed(
            data['H'], data['W'], data['y'], data['old_logps'], data['cm'], data['adv'],
            epsilon_low=0.05, epsilon_high=0.05
        )
        
        # Tighter clipping should affect the loss
        assert torch.isfinite(loss_tight).all()
        # The exact relationship depends on the data, so just check finitude
        
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")  
    def test_completion_mask(self, sample_data):
        """Test completion mask functionality."""
        data, (B, T, K, V) = sample_data
        
        # All tokens active
        cm_full = torch.ones_like(data['cm'])
        loss_full = cublas_triton_streamed_selective_logp_grpo_packed(
            data['H'], data['W'], data['y'], data['old_logps'], cm_full, data['adv']
        )
        
        # Half tokens active
        cm_half = torch.zeros_like(data['cm'])
        cm_half[:, T//2:] = 1.0
        loss_half = cublas_triton_streamed_selective_logp_grpo_packed(
            data['H'], data['W'], data['y'], data['old_logps'], cm_half, data['adv']
        )
        
        # Different masks should generally give different results
        # (unless the model is perfectly uniform, which is unlikely)
        assert torch.isfinite(loss_full).all()
        assert torch.isfinite(loss_half).all()
        
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_no_valid_tokens(self, sample_data):
        """Test behavior with no valid tokens."""
        data, (B, T, K, V) = sample_data
        
        # Zero completion mask
        cm_zero = torch.zeros_like(data['cm'])
        
        loss = cublas_triton_streamed_selective_logp_grpo_packed(
            data['H'], data['W'], data['y'], data['old_logps'], cm_zero, data['adv']
        )
        
        # Should return zero loss
        assert loss.item() == 0.0
        
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_chunk_sizes(self, sample_data):
        """Test different chunk sizes."""
        data, (B, T, K, V) = sample_data
        
        # Auto chunk size
        loss_auto = cublas_triton_streamed_selective_logp_grpo_packed(
            data['H'], data['W'], data['y'], data['old_logps'], data['cm'], data['adv'],
            chunk_size=None
        )
        
        # Fixed chunk sizes
        chunk_sizes = [128, 256, 512]
        for chunk_size in chunk_sizes:
            if chunk_size <= V:  # Valid chunk size
                loss_fixed = cublas_triton_streamed_selective_logp_grpo_packed(
                    data['H'], data['W'], data['y'], data['old_logps'], data['cm'], data['adv'],
                    chunk_size=chunk_size
                )
                
                # Should be very close (numerical precision differences only)
                assert torch.allclose(loss_auto, loss_fixed, atol=1e-6, rtol=1e-6)
                
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_softcap(self, sample_data):
        """Test softcap functionality."""
        data, (B, T, K, V) = sample_data
        
        loss_no_cap = cublas_triton_streamed_selective_logp_grpo_packed(
            data['H'], data['W'], data['y'], data['old_logps'], data['cm'], data['adv'],
            softcap=None
        )
        
        loss_with_cap = cublas_triton_streamed_selective_logp_grpo_packed(
            data['H'], data['W'], data['y'], data['old_logps'], data['cm'], data['adv'],
            softcap=10.0
        )
        
        assert torch.isfinite(loss_no_cap).all()
        assert torch.isfinite(loss_with_cap).all()
        
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_different_dtypes(self, device):
        """Test different input data types."""
        B, T, K, V = 2, 16, 64, 500
        
        # BF16
        H_bf16 = torch.randn(B, T, K, device=device, dtype=torch.bfloat16)
        W_bf16 = torch.randn(V, K, device=device, dtype=torch.bfloat16)
        
        # FP16
        H_fp16 = H_bf16.to(torch.float16)
        W_fp16 = W_bf16.to(torch.float16)
        
        # Common inputs
        y = torch.randint(0, V, (B, T), device=device)
        old_logps = torch.randn(B, T, device=device, dtype=torch.float32)
        cm = torch.ones(B, T, device=device, dtype=torch.float32)
        adv = torch.randn(B, device=device, dtype=torch.float32)
        
        # Both should work
        loss_bf16 = cublas_triton_streamed_selective_logp_grpo_packed(
            H_bf16, W_bf16, y, old_logps, cm, adv
        )
        
        loss_fp16 = cublas_triton_streamed_selective_logp_grpo_packed(
            H_fp16, W_fp16, y, old_logps, cm, adv
        )
        
        assert torch.isfinite(loss_bf16).all()
        assert torch.isfinite(loss_fp16).all()
        # Results should be close but not identical due to precision differences
        assert torch.allclose(loss_bf16, loss_fp16, atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    pytest.main([__file__])
