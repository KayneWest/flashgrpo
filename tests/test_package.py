"""
Test package-level functionality and imports.
"""

import pytest


def test_package_import():
    """Test that the main package imports correctly."""
    import flashgrpo
    
    # Check version exists
    assert hasattr(flashgrpo, '__version__')
    assert isinstance(flashgrpo.__version__, str)
    
    # Check author info
    assert hasattr(flashgrpo, '__author__')
    assert hasattr(flashgrpo, '__email__')


def test_main_exports():
    """Test that main exports are available."""
    import flashgrpo
    
    # Main classes should be importable
    assert hasattr(flashgrpo, 'GRPOCuBLASxTritonPacked')
    assert hasattr(flashgrpo, 'CuBLASxTritonGRPOPackedFn')
    
    # Functional interface
    assert hasattr(flashgrpo, 'cublas_triton_streamed_selective_logp_grpo_packed')
    
    # Utils
    assert hasattr(flashgrpo, 'benchmark_cublas_triton_streamed_packed')
    assert hasattr(flashgrpo, 'choose_chunk_size')


def test_direct_imports():
    """Test direct imports from submodules.""" 
    # Should be able to import main classes directly
    from flashgrpo import GRPOCuBLASxTritonPacked
    from flashgrpo import CuBLASxTritonGRPOPackedFn
    from flashgrpo import cublas_triton_streamed_selective_logp_grpo_packed
    
    # Check they are callable/instantiable
    assert callable(GRPOCuBLASxTritonPacked)
    assert callable(CuBLASxTritonGRPOPackedFn)
    assert callable(cublas_triton_streamed_selective_logp_grpo_packed)


def test_submodule_imports():
    """Test that submodules can be imported."""
    # Kernels
    from flashgrpo.kernels import reduce_chunk_online_lse, finalize_grpo_1d
    from flashgrpo.kernels import bwd_dx_from_tile, bwd_dwdb_from_tile
    
    # Ops
    from flashgrpo.ops import GRPOCuBLASxTritonPacked, CuBLASxTritonGRPOPackedFn
    from flashgrpo.ops import cublas_triton_streamed_selective_logp_grpo_packed
    
    # Utils
    from flashgrpo.utils import choose_chunk_size, benchmark_cublas_triton_streamed_packed


def test_grpo_instantiation():
    """Test that GRPO can be instantiated with default parameters."""
    from flashgrpo import GRPOCuBLASxTritonPacked
    
    # Default instantiation should work
    grpo_op = GRPOCuBLASxTritonPacked()
    
    # Check default parameter values
    assert grpo_op.temperature == 1.0
    assert grpo_op.eps_low == 0.2
    assert grpo_op.eps_high == 0.2
    assert grpo_op.delta is None
    assert grpo_op.softcap is None
    assert grpo_op.chunk_size is None
    assert grpo_op.max_temp_mb == 768
    assert grpo_op.beta == 0.0


def test_grpo_custom_parameters():
    """Test GRPO with custom parameters."""
    from flashgrpo import GRPOCuBLASxTritonPacked
    
    grpo_op = GRPOCuBLASxTritonPacked(
        temperature=0.5,
        epsilon_low=0.1,
        epsilon_high=0.3,
        delta=2.0,
        softcap=20.0,
        chunk_size=4096,
        max_temp_mb=1024,
        beta=0.05
    )
    
    assert grpo_op.temperature == 0.5
    assert grpo_op.eps_low == 0.1
    assert grpo_op.eps_high == 0.3
    assert grpo_op.delta == 2.0
    assert grpo_op.softcap == 20.0
    assert grpo_op.chunk_size == 4096
    assert grpo_op.max_temp_mb == 1024
    assert grpo_op.beta == 0.05


def test_utils_functionality():
    """Test basic utils functionality."""
    from flashgrpo.utils import choose_chunk_size, estimate_memory_usage
    
    # choose_chunk_size should return reasonable values
    chunk_size = choose_chunk_size(N_rows=100, V=1000, dtype_bytes=2)
    assert isinstance(chunk_size, int)
    assert chunk_size > 0
    assert chunk_size <= 1000
    
    # estimate_memory_usage should return dict with expected keys
    estimates = estimate_memory_usage(B=2, T=64, K=512, V=1000)
    assert isinstance(estimates, dict)
    assert 'forward_peak' in estimates
    assert 'backward_peak' in estimates
    assert all(v >= 0 for v in estimates.values())


if __name__ == "__main__":
    pytest.main([__file__])
