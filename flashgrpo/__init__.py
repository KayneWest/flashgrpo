"""
FlashGRPO: High-Performance GRPO Implementation with cuBLAS and Triton

A foundation lab quality implementation of Group Relative Policy Optimization (GRPO)
optimized for large language model training with hybrid cuBLAS and Triton kernels.

Key features:
- Memory-efficient streaming computation over large vocabularies
- BF16/FP16 support with mixed precision
- Fused kernels for optimal GPU utilization
- Support for bias terms and softcapping
- Optional KL regularization with reference model
- Differentiable with proper gradients for all parameters

Author: Foundation Lab
"""

__version__ = "0.1.0"
__author__ = "Foundation Lab"
__email__ = "research@foundationlab.ai"

from .ops.grpo import GRPOCuBLASxTritonPacked, CuBLASxTritonGRPOPackedFn
from .ops.functional import cublas_triton_streamed_selective_logp_grpo_packed
from .utils.benchmark import benchmark_cublas_triton_streamed_packed
from .utils.memory import choose_chunk_size, estimate_memory_usage

__all__ = [
    "GRPOCuBLASxTritonPacked",
    "CuBLASxTritonGRPOPackedFn", 
    "cublas_triton_streamed_selective_logp_grpo_packed",
    "benchmark_cublas_triton_streamed_packed",
    "choose_chunk_size",
    "estimate_memory_usage",
]
