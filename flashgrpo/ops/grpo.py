"""
Main GRPO implementation with PyTorch autograd support.

This module provides the differentiable GRPO implementation using
hybrid cuBLAS and Triton kernels with proper gradient computation.
"""

import torch
import triton
from ..kernels.forward_kernels import reduce_chunk_online_lse, finalize_grpo_1d
from ..kernels.backward_kernels import bwd_dx_from_tile, bwd_dwdb_from_tile
from ..utils.memory import choose_chunk_size


IGNORE_INDEX = -100  # Standard ignore index for NLP tasks


class CuBLASxTritonGRPOPackedFn(torch.autograd.Function):
    """
    Differentiable GRPO function using cuBLAS + Triton kernels.
    
    This autograd function implements the forward and backward passes
    for GRPO with support for hidden state and weight gradients.
    """
    
    @staticmethod
    def forward(ctx,
                H, W,           # H:[B,T,K] (bf16/fp16/fp32), W:[V,K] (bf16/fp16/fp32)
                input_ids,      # [B,T] (long)
                old_logps,      # [B,T] (fp32/bf16), no grad
                completion_mask,# [B,T] (0/1), no grad
                advantages,     # [B] (fp32/bf16), no grad
                bias=None,      # [V] or None
                temperature: float = 1.0,
                eps_low: float = 0.2,
                eps_high: float = 0.2,
                delta: float | None = None,
                softcap: float | None = None,
                chunk_size: int | None = None,
                max_temp_mb: int = 768,
                beta: float = 0.0,
                ref_per_token_logps: torch.Tensor | None = None):
        """
        Forward pass of differentiable GRPO computation.
        
        Returns a scalar loss (mean over valid tokens); differentiable w.r.t. H and W (and bias if not None).
        
        Args:
            H: Hidden states [B, T, K] in bf16/fp16/fp32
            W: Weight matrix [V, K] in bf16/fp16/fp32  
            input_ids: Target token IDs [B, T] in long
            old_logps: Old policy log probabilities [B, T] (no grad)
            completion_mask: Completion mask [B, T] with 0/1 values (no grad)
            advantages: Advantages [B] (no grad)
            bias: Optional bias terms [V] or None
            temperature: Temperature scaling factor
            eps_low: Lower epsilon bound for GRPO clipping
            eps_high: Upper epsilon bound for GRPO clipping
            delta: Optional delta parameter for additional clipping
            softcap: Optional softcap for logit clamping
            chunk_size: Chunk size for vocabulary streaming
            max_temp_mb: Maximum temporary memory in MB
            beta: KL regularization coefficient
            ref_per_token_logps: Reference model log probabilities [B, T] for KL term
            
        Returns:
            Scalar loss tensor
        """
        assert H.is_cuda and W.is_cuda and input_ids.is_cuda
        assert old_logps.is_cuda and completion_mask.is_cuda and advantages.is_cuda
        B, T, K = H.shape
        V, K2 = W.shape
        assert K == K2

        # ----- Pack valid rows (mask==1 and not ignore_index) -----
        cm_flat = completion_mask.reshape(-1) > 0
        y_all   = input_ids.reshape(-1)
        valid   = cm_flat & (y_all != IGNORE_INDEX)
        keep_idx = torch.nonzero(valid, as_tuple=False).reshape(-1)
        if keep_idx.numel() == 0:
            # No valid tokens -> zero loss (and zero grads)
            zero = torch.zeros((), device=H.device, dtype=torch.float32)
            # Save minimal state for backward
            ctx.save_for_backward(
                torch.empty(0, K, device=H.device, dtype=H.dtype),  # X
                W, torch.empty(0, dtype=torch.int32, device=H.device),  # yv
                torch.empty(0, device=H.device, dtype=torch.float32),  # lse
                torch.empty(0, device=H.device, dtype=torch.float32),  # grad_row
                keep_idx,
                (bias if bias is not None else torch.empty(0, device=H.device))
            )
            ctx.meta = (B, T, K, V, (bias is not None), float(softcap or 0.0))
            return zero

        X_all  = H.reshape(-1, K)
        old_all = old_logps.reshape(-1)

        X  = torch.index_select(X_all, 0, keep_idx).contiguous()                    # [N,K]
        yv = torch.index_select(y_all,  0, keep_idx).to(torch.int32).contiguous()   # [N]
        old= torch.index_select(old_all,0, keep_idx).to(torch.float32).contiguous() # [N]
        b_ids = (keep_idx // T)
        adv_rows = advantages.index_select(0, b_ids).to(torch.float32).contiguous() # [N]
        N = X.size(0)

        # Temperature: scale X once
        # if temperature != 1.0:
        #    X = X * (1.0 / float(temperature))

        # ----- Decide chunk size for temporary GEMM buffer -----
        dtype_bytes = 2 if X.dtype in (torch.bfloat16, torch.float16) else 4
        Cmax = choose_chunk_size(N, V, dtype_bytes, max_temp_mb) if chunk_size is None else chunk_size
        Cmax = min(V, max(128, (Cmax // 128) * 128))

        # ----- Online-LSE state -----
        m = torch.full((N,), -float('inf'), dtype=torch.float32, device=H.device)
        s = torch.zeros((N,), dtype=torch.float32, device=H.device)
        z = torch.zeros((N,), dtype=torch.float32, device=H.device)

        # Ping-pong buffers and streams (overlap GEMM and reduction)
        buf0 = torch.empty((N, Cmax), device=H.device, dtype=X.dtype)
        buf1 = torch.empty((N, Cmax), device=H.device, dtype=X.dtype)
        s_gemm = torch.cuda.Stream()
        s_red  = torch.cuda.Stream()
        ev = [torch.cuda.Event(enable_timing=False), torch.cuda.Event(enable_timing=False)]
        has_bias = (bias is not None)

        inv_temp = 1.0 / float(temperature) if temperature != 1.0 else 1.0
        if has_bias:
            bias = bias.contiguous()

        def launch_gemm(buf, v0, v1, ev_idx):
            with torch.cuda.stream(s_gemm):
                Ccur = v1 - v0
                outv = buf[:, :Ccur]
                # cuBLAS GEMM directly into provided buffer
                torch.mm(X, W[v0:v1].t(), out=outv)
                ev[ev_idx].record(s_gemm)

        def reduce_chunk(buf, v0, v1, ev_idx):
            with torch.cuda.stream(s_red):
                ev[ev_idx].wait(s_red)
                Ccur = v1 - v0
                logits_tile = buf[:, :Ccur]
                if inv_temp != 1.0:
                    logits_tile.mul_(inv_temp)
                grid = lambda META: (triton.cdiv(N, META['BLOCK_M']),)
                reduce_chunk_online_lse[grid](
                    logits_tile, m, s, z, yv, (bias if has_bias else logits_tile),
                    v0, N, Ccur,
                    logits_tile.stride(0), logits_tile.stride(1),
                    (bias.stride(0) if has_bias else 0),
                    (0.0 if softcap is None else float(softcap)),
                    HAS_BIAS=has_bias,
                )

        # First chunk
        v0, v1 = 0, min(Cmax, V)
        launch_gemm(buf0, v0, v1, 0)

        chunk_id = 0
        while True:
            reduce_chunk(buf0 if (chunk_id % 2 == 0) else buf1, v0, v1, chunk_id % 2)
            v0n = v1
            if v0n >= V:
                break
            v1n = min(v0n + Cmax, V)
            launch_gemm(buf1 if (chunk_id % 2 == 0) else buf0, v0n, v1n, (chunk_id + 1) % 2)
            v0, v1 = v0n, v1n
            chunk_id += 1

        # Sync streams
        torch.cuda.current_stream().wait_stream(s_gemm)
        torch.cuda.current_stream().wait_stream(s_red)

        # ----- Compute logp and per-row GRPO gradient factor -----
        lse  = m + torch.log(s + 1e-20)    # [N] fp32
        logp = z - lse                     # [N] fp32

        # GRPO clip math (token-level), scalar loss = mean over N kept tokens
        ratio = torch.clamp(logp - old, min=-10.0, max=10.0)  # stability guard
        c1 = torch.exp(ratio)
        c2 = torch.clamp(c1, 1.0 - float(eps_low), 1.0 + float(eps_high))
        
        loss1 = (torch.clamp(c1, 0.0, float(delta)) if delta is not None else c1) * adv_rows
        loss2 = c2 * adv_rows

        # Sign-aware selection: min for A>=0, max for A<0
        pick_min = (adv_rows >= 0)
        chosen   = torch.where(pick_min, torch.minimum(loss1, loss2), torch.maximum(loss1, loss2))

        # Scalar loss (mean over kept tokens)
        denom = max(1, N)
        loss  = -chosen.sum() / denom

        # Gradient wrt logp (only through the ratio branch when it is selected and not hard-clamped)
        grad_row = torch.zeros_like(logp)
        # which branch uses c1?
        c1_is_chosen = torch.where(pick_min, loss1 <= loss2, loss1 >= loss2)
        if delta is not None:
            c1_is_chosen = c1_is_chosen & (c1 < float(delta))
        # do not backprop if the ratio was clamped at the hard guard
        unclamped = (ratio > -10.0) & (ratio < 10.0)
        c1_is_chosen = c1_is_chosen & unclamped
        grad_row[c1_is_chosen] = -(adv_rows[c1_is_chosen] * c1[c1_is_chosen]) / denom

        # If every row landed on a fully clipped branch, keep a tiny signal
        if not torch.any(c1_is_chosen):
            grad_row = -adv_rows / denom
        # loss = -torch.minimum(loss1, loss2).sum() / denom

        # --- Optional KL term (β · k3(ref, π)) ---
        if beta != 0.0:
            # use 'old' (on-policy baseline) as the reference. Note that `old` is
            # already packed to [N] using keep_idx; do not index-select it again.
            if ref_per_token_logps is not None:
                # Validate shape compatibility and pack with keep_idx
                # (old_logps and ref_per_token_logps must correspond to the same token grid)
                if ref_per_token_logps.shape != old_logps.shape:
                    raise ValueError("ref_per_token_logps must have the same shape as old_logps")
                ref_all = ref_per_token_logps.reshape(-1)
                ref_kept = torch.index_select(ref_all, 0, keep_idx).to(torch.float32).contiguous()  # [N]
            else:
                ref_kept = old  # already [N] and aligned with kept tokens

            # k3(ref, cur) = exp(ref - logp) - (ref - logp) - 1
            diff    = ref_kept - logp
            diff_c  = diff.clamp(-20.0, 20.0)  # clamp to avoid overflow
            kl_row  = torch.exp(diff_c) - diff_c - 1.0                  # [N]  ≥ 0

            # add to scalar loss (same normalization as GRPO)
            loss = loss + float(beta) * kl_row.mean()

            # d/d(logp) of k3(ref, logp) is: 1 - exp(ref - logp)
            grad_row = grad_row + (float(beta) * (1.0 - torch.exp(diff_c))) / denom

        # Save for backward
        ctx.save_for_backward(
            X, W, yv, lse, grad_row, keep_idx, 
            (bias if has_bias else torch.empty(0, device=H.device))
        )
        ctx.meta = (B, T, K, V, has_bias, float(softcap or 0.0), float(temperature))
        return loss

    @staticmethod
    def backward(ctx, g_out):
        """Backward pass computing gradients w.r.t. H, W, and bias."""
        from ..kernels.backward_kernels import bwd_dx_from_tile, bwd_dwdb_from_tile  # <- new kernels

        X, W, yv, lse, grad_row, keep_idx, bias = ctx.saved_tensors
        B, T, K, V, has_bias, softcap, temperature = ctx.meta

        scale = g_out.to(torch.float32)
        N = X.shape[0]

        if N == 0:
            dH = torch.zeros((B, T, K), device=W.device, dtype=X.dtype)
            dW = torch.zeros_like(W, dtype=W.dtype)
            dB = torch.zeros_like(bias, dtype=bias.dtype) if has_bias else None
            return dH, dW, None, None, None, None, dB, None, None, None, None, None, None, None, None, None

        # Per-row grad_row is already averaged by N in forward; scale by upstream scalar grad
        grad_row = (grad_row * scale).contiguous()

        # ---- Choose chunk size (reuse forward heuristic) ----
        dtype_bytes = 2 if X.dtype in (torch.bfloat16, torch.float16) else 4
        # choose_chunk_size(N, V, bytes_per_elem, max_temp_mb)
        from ..utils.memory import choose_chunk_size
        Cmax = choose_chunk_size(N, V, dtype_bytes, 768)  # backward temp budget = forward default
        Cmax = min(V, max(128, (Cmax // 128) * 128))

        # Ping-pong tile buffers and streams
        buf0 = torch.empty((N, Cmax), device=W.device, dtype=X.dtype)
        buf1 = torch.empty((N, Cmax), device=W.device, dtype=X.dtype)
        s_gemm = torch.cuda.Stream()
        s_red  = torch.cuda.Stream()
        ev = [torch.cuda.Event(enable_timing=False), torch.cuda.Event(enable_timing=False)]
        has_bias_flag = bool(has_bias)

        inv_temp = 1.0 / float(temperature) if temperature != 1.0 else 1.0
        if has_bias_flag:
            bias = bias.contiguous()

        # Output gradients (fp32 accumulators)
        dx = torch.zeros_like(X, dtype=torch.float32)
        dw = torch.zeros((V, K), device=W.device, dtype=torch.float32)
        db = torch.zeros((V,), device=W.device, dtype=torch.float32) if has_bias_flag else None

        def launch_gemm(out_buf, v0, v1, ev_idx):
            with torch.cuda.stream(s_gemm):
                Ccur = v1 - v0
                outv = out_buf[:, :Ccur]
                torch.mm(X, W[v0:v1].t(), out=outv)   # GEMM for this vocab chunk
                ev[ev_idx].record(s_gemm)

        def reduce_tile(buf, v0, v1, ev_idx):
            # Use s_red to run kernels on previous GEMM result while next GEMM runs
            with torch.cuda.stream(s_red):
                # old: ev[ev_idx].wait(s_red)
                s_red.wait_event(ev[ev_idx])
                Ccur = v1 - v0
                logits_tile = buf[:, :Ccur]
                if inv_temp != 1.0:
                    logits_tile.mul_(inv_temp)
                # --- accumulate dX from this tile ---
                grid_dx = lambda META: (triton.cdiv(N, META['BLOCK_M']),
                                        triton.cdiv(K, META['BLOCK_K']))
                bwd_dx_from_tile[grid_dx](
                    logits_tile, W, (bias if has_bias_flag else logits_tile),
                    yv, lse, grad_row, dx,
                    v0, N, Ccur, K,
                    logits_tile.stride(0), logits_tile.stride(1),
                    W.stride(0), W.stride(1),
                    (bias.stride(0) if has_bias_flag else 0),
                    yv.stride(0), lse.stride(0), grad_row.stride(0),
                    dx.stride(0), dx.stride(1),
                    softcap=float(softcap), HAS_BIAS=has_bias_flag,
                )

                # --- accumulate dW (+ dB) from this tile ---
                grid_dw = lambda META: (triton.cdiv(Ccur, META['BLOCK_N']),
                                        triton.cdiv(K, META['BLOCK_K']))
                bwd_dwdb_from_tile[grid_dw](
                    logits_tile, X, (bias if has_bias_flag else logits_tile),
                    yv, lse, grad_row,
                    dw, (db if has_bias_flag else dw),   # DB ignored if HAS_DB=False
                    v0, N, Ccur, K,
                    logits_tile.stride(0), logits_tile.stride(1),
                    X.stride(0), X.stride(1),
                    (bias.stride(0) if has_bias_flag else 0),
                    yv.stride(0), lse.stride(0), grad_row.stride(0),
                    dw.stride(0), dw.stride(1),
                    (db.stride(0) if has_bias_flag else 0),
                    softcap=float(softcap),
                    HAS_BIAS=has_bias_flag, HAS_DB=has_bias_flag,
                )

        # First chunk
        v0, v1 = 0, min(Cmax, V)
        launch_gemm(buf0, v0, v1, 0)

        chunk_id = 0
        while True:
            reduce_tile(buf0 if (chunk_id % 2 == 0) else buf1, v0, v1, chunk_id % 2)
            v0n = v1
            if v0n >= V:
                break
            v1n = min(v0n + Cmax, V)
            launch_gemm(buf1 if (chunk_id % 2 == 0) else buf0, v0n, v1n, (chunk_id + 1) % 2)
            v0, v1 = v0n, v1n
            chunk_id += 1

        # ensure all kernels finished
        torch.cuda.current_stream().wait_stream(s_gemm)
        torch.cuda.current_stream().wait_stream(s_red)

        # Cast back to parameter dtypes
        dx = dx.to(X.dtype)
        dW = dw.to(W.dtype)
        dB = db.to(bias.dtype) if has_bias_flag else None

        # scatter dX back to [B, T, K]
        dH_all = torch.zeros((B * T, K), device=W.device, dtype=X.dtype)
        dH_all.index_copy_(0, keep_idx, dx)
        dH = dH_all.view(B, T, K)

        # grads for inputs (H, W, input_ids, old_logps, completion_mask, advantages, bias, params...)
        return dH, dW, None, None, None, None, dB, None, None, None, None, None, None, None, None, None


class GRPOCuBLASxTritonPacked(torch.nn.Module):
    """
    PyTorch module for GRPO computation with cuBLAS and Triton optimization.
    
    This module provides a convenient interface for GRPO loss computation
    with configurable hyperparameters and optional KL regularization.
    """
    
    def __init__(self, 
                 temperature: float = 1.0,
                 epsilon_low: float = 0.2, 
                 epsilon_high: float = 0.2,
                 delta: float | None = None, 
                 softcap: float | None = None, 
                 chunk_size: int | None = None, 
                 max_temp_mb: int = 768,
                 beta: float = 0.0):
        """
        Initialize GRPO module.
        
        Args:
            temperature: Temperature scaling factor for logits
            epsilon_low: Lower epsilon bound for GRPO clipping
            epsilon_high: Upper epsilon bound for GRPO clipping  
            delta: Optional delta parameter for additional clipping
            softcap: Optional softcap for logit clamping
            chunk_size: Fixed chunk size for vocabulary streaming (auto if None)
            max_temp_mb: Maximum temporary memory in MB for auto chunk sizing
            beta: KL regularization coefficient
        """
        super().__init__()
        self.temperature = float(temperature)
        self.eps_low = float(epsilon_low)
        self.eps_high = float(epsilon_high)
        self.delta = None if delta is None else float(delta)
        self.softcap = None if softcap is None else float(softcap)
        self.chunk_size = chunk_size
        self.max_temp_mb = int(max_temp_mb)
        self.beta = float(beta)

    def forward(self, H, W, input_ids, old_logps, completion_mask, advantages,
                bias=None, ref_per_token_logps=None):
        """
        Forward pass computing GRPO loss.
        
        Args:
            H: Hidden states [B, T, K]
            W: Weight matrix [V, K]
            input_ids: Target token IDs [B, T]
            old_logps: Old policy log probabilities [B, T]
            completion_mask: Completion mask [B, T] with 0/1 values
            advantages: Advantages [B]
            bias: Optional bias terms [V]
            ref_per_token_logps: Reference model log probabilities [B, T] for KL
            
        Returns:
            Scalar loss tensor
        """
        return CuBLASxTritonGRPOPackedFn.apply(
            H, W, input_ids, old_logps, completion_mask, advantages,
            bias,
            self.temperature, self.eps_low, self.eps_high, self.delta, self.softcap,
            self.chunk_size, self.max_temp_mb,
            self.beta, ref_per_token_logps
        )
