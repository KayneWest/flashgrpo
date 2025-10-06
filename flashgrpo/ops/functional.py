"""
Functional interface for GRPO operations.

This module provides the functional (non-differentiable) implementation
of the GRPO algorithm using hybrid cuBLAS and Triton kernels.
"""

import torch
import triton
from ..kernels.forward_kernels import reduce_chunk_online_lse, finalize_grpo_1d
from ..utils.memory import choose_chunk_size


@torch.no_grad()
def cublas_triton_streamed_selective_logp_grpo_packed(
    H: torch.Tensor,        # [B, T, K] bf16/fp16/fp32
    W: torch.Tensor,        # [V, K]    bf16/fp16/fp32
    y: torch.Tensor,        # [B, T]    long
    old_logps: torch.Tensor,# [B, T]    fp32/bf16
    cm: torch.Tensor,       # [B, T]    0/1
    adv: torch.Tensor,      # [B]       fp32/bf16
    *,
    bias: torch.Tensor | None = None,    # [V] or None
    temperature: float = 1.0,
    epsilon_low: float = 0.2,
    epsilon_high: float = 0.2,
    delta: float | None = None,
    softcap: float | None = None,
    chunk_size: int | None = None,
    max_temp_mb: int = 768,
) -> torch.Tensor:
    """
    Functional interface for GRPO computation (non-differentiable).
    
    Hybrid path:
      - Pack valid rows.
      - Stream cuBLAS GEMM over vocab in chunks (bf16 is ideal).
      - Triton reducer does online-LSE + target gather + (optional) bias add.
      - Final 1D GRPO kernel on packed rows; mean over valid tokens.
    
    Args:
        H: Hidden states [B, T, K] in bf16/fp16/fp32
        W: Weight matrix [V, K] in bf16/fp16/fp32
        y: Target token IDs [B, T] in long
        old_logps: Old policy log probabilities [B, T] in fp32/bf16
        cm: Completion mask [B, T] with 0/1 values
        adv: Advantages [B] in fp32/bf16
        bias: Optional bias terms [V] or None
        temperature: Temperature scaling factor
        epsilon_low: Lower epsilon bound for GRPO clipping
        epsilon_high: Upper epsilon bound for GRPO clipping  
        delta: Optional delta parameter for additional clipping
        softcap: Optional softcap for logit clamping
        chunk_size: Chunk size for vocabulary streaming (auto if None)
        max_temp_mb: Maximum temporary memory in MB
        
    Returns:
        Scalar loss tensor (mean over valid tokens)
    """
    assert H.is_cuda and W.is_cuda and y.is_cuda and old_logps.is_cuda and cm.is_cuda and adv.is_cuda
    B, T, K = H.shape
    V, K2 = W.shape
    assert K == K2

    device = H.device
    dtype  = H.dtype  # bf16 strongly recommended

    # 1) Pack valid rows
    cm_flat = cm.reshape(-1)
    keep_idx = torch.nonzero(cm_flat > 0, as_tuple=False).reshape(-1)
    if keep_idx.numel() == 0:
        return torch.zeros((), device=device, dtype=torch.float32)

    X_all = H.reshape(-1, K)                    # [B*T, K]
    y_all = y.reshape(-1)                       # [B*T]
    old_all = old_logps.reshape(-1)             # [B*T]

    X = torch.index_select(X_all, 0, keep_idx).contiguous()  # [N, K]
    yv = torch.index_select(y_all, 0, keep_idx).to(torch.int32).contiguous()
    old = torch.index_select(old_all, 0, keep_idx).to(torch.float32).contiguous()

    N = X.shape[0]                              # packed rows
    b_ids = (keep_idx // T).to(torch.int32)
    adv_rows = adv[b_ids].to(torch.float32).contiguous()

    # Temperature scaling by scaling H once (cheaper than scaling logits)
    # remove this. 
    # if temperature != 1.0:
    #     X = X * (1.0 / float(temperature))

    # Decide chunk size for temporary GEMM buffer.
    # We compute GEMM into FP32 buffers for numeric stability across dtypes.
    buf_dtype = torch.float32
    buf_bytes = 4
    if chunk_size is None:
        chunk_size = choose_chunk_size(N, V, buf_bytes, max_temp_mb=max_temp_mb)
    # Align to 128 and cap by V (keep reasonable upper bound)
    chunk_size = min(chunk_size, 32768)  # or 65536; benchmark both
    chunk_size = min(V, max(128, (chunk_size // 128) * 128))

    # 2) Online-LSE state
    m = torch.full((N,), -float('inf'), dtype=torch.float32, device=device)
    s = torch.zeros((N,), dtype=torch.float32, device=device)
    z = torch.zeros((N,), dtype=torch.float32, device=device)

    # 3) Ping-pong buffers + streams (overlap GEMM with reduction)
    Cmax = chunk_size
    # Use FP32 buffers to avoid bf16/fp16 quantization of logits before reduction
    buf0 = torch.empty((N, Cmax), device=device, dtype=buf_dtype)
    buf1 = torch.empty((N, Cmax), device=device, dtype=buf_dtype)
    s_gemm = torch.cuda.Stream()
    s_red  = torch.cuda.Stream()
    ev = [torch.cuda.Event(enable_timing=False), torch.cuda.Event(enable_timing=False)]

    inv_temp = 1.0 / float(temperature) if temperature != 1.0 else 1.0
    has_bias = bias is not None
    if has_bias:
        bias = bias.contiguous()

    # Helper: launch GEMM into a prealloc buffer with addmm(out=...)
    def launch_gemm_into(buf: torch.Tensor, v0: int, v1: int, ev_idx: int):
        with torch.cuda.stream(s_gemm):
            Ccur = v1 - v0
            # exact-shape view -> avoids resize warning
            buf_n = buf[:, :Ccur]
            # pure GEMM, no read of buf_n
            # torch.mm(X, W[v0:v1].t(), out=buf_n)
            # GEMM in FP32 for stability across input dtypes:
            # upcast inputs, compute in FP32, write FP32 logits
            torch.mm(
                X.to(torch.float32), W[v0:v1].to(torch.float32).t(), out=buf_n
            )
            ev[ev_idx].record(s_gemm)

    def reduce_from(buf: torch.Tensor, v0: int, v1: int, ev_idx: int):
        with torch.cuda.stream(s_red):
            # Correct synchronization: the reduction stream waits on the GEMM event
            # ev[ev_idx].wait(s_red)
            s_red.wait_event(ev[ev_idx])
            Ccur = v1 - v0
            logits_n = buf[:, :Ccur]  # match the current chunk width
            if inv_temp != 1.0:
                logits_n.mul_(inv_temp)
            grid = lambda META: (triton.cdiv(N, META['BLOCK_M']),)
            reduce_chunk_online_lse[grid](
                logits_n, m, s, z, yv, bias if has_bias else logits_n,  # dummy ptr if no bias
                v0, N, Ccur,
                logits_n.stride(0), logits_n.stride(1),
                (bias.stride(0) if has_bias else 0),
                (0.0 if softcap is None else float(softcap)),
                HAS_BIAS=has_bias,
            )

    # Warm up first chunk
    v0 = 0
    v1 = min(Cmax, V)
    launch_gemm_into(buf0, v0, v1, 0)

    chunk_id = 0
    while True:
        # Reduce previous chunk while next GEMM runs
        reduce_from(buf0 if (chunk_id % 2 == 0) else buf1, v0, v1, chunk_id % 2)

        # Next chunk
        v0_next = v1
        if v0_next >= V:
            break
        v1_next = min(v0_next + Cmax, V)
        launch_gemm_into(buf1 if (chunk_id % 2 == 0) else buf0, v0_next, v1_next, (chunk_id + 1) % 2)

        v0, v1 = v0_next, v1_next
        chunk_id += 1

    # Join streams
    torch.cuda.current_stream().wait_stream(s_gemm)
    torch.cuda.current_stream().wait_stream(s_red)

    # 4) Finalize: per-row GRPO on packed rows (1D kernel)
    out = torch.empty_like(old, dtype=torch.float32)
    grid1d = lambda META: (triton.cdiv(N, META['BLOCK']),)
    finalize_grpo_1d[grid1d](
        m, s, z, old, adv_rows, out,
        N,
        float(epsilon_low), float(epsilon_high),
        (0.0 if delta is None else float(delta)),
        delta is not None,
    )

    # Exact mean over valid tokens
    return out.sum() / max(1, N)
