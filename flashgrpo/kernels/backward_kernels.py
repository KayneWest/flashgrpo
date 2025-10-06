# flashgrpo/kernels/backward_kernels.py
"""
Backward pass Triton kernels for GRPO gradient computation.

These kernels implement the backward pass of the GRPO algorithm:
1. Gradient computation w.r.t. hidden states (dX)
2. Gradient computation w.r.t. weight matrix and bias (dW, dB)
"""

import triton
import triton.language as tl


# -------------------------
# Backward from streamed tiles: accumulate dX
# -------------------------
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 64,  'num_warps': 4, 'num_stages': 2}),
        triton.Config({'BLOCK_M':  64, 'BLOCK_N': 128, 'BLOCK_K': 64,  'num_warps': 4, 'num_stages': 2}),
        triton.Config({'BLOCK_M':  64, 'BLOCK_N':  64, 'BLOCK_K': 128, 'num_warps': 4, 'num_stages': 2}),
    ],
    key=[],
)
@triton.jit
def bwd_dx_from_tile(
    LOGITS,       # [N, C] (tile) bf16/fp16/fp32  (row-major)
    W,            # [V, K] bf16/fp16/fp32 (row-major)
    BIAS,         # [V] or dummy
    Y,            # [N] int32 (global target ids)
    LSE,          # [N] fp32
    GRAD_ROW,     # [N] fp32 (dL/d logp per row, already includes 1/N & KL)
    DX,           # [N, K] fp32 (in/out): accumulate
    V0: tl.int32, # starting vocab index for this tile
    N:  tl.int32, # rows
    C:  tl.int32, # columns in this tile
    K:  tl.int32, # hidden dim
    STR_LM: tl.int32, STR_LN: tl.int32,    # LOGITS strides
    STR_WV: tl.int32, STR_WK: tl.int32,    # W strides
    STR_B:  tl.int32,                      # BIAS stride (0 if none)
    STR_Y:  tl.int32, STR_LSE: tl.int32, STR_GR: tl.int32,  # 1D strides
    STR_DXM: tl.int32, STR_DXK: tl.int32,  # DX strides
    softcap: tl.float32,                   # 0 => disabled
    HAS_BIAS: tl.constexpr,                # compile-time switch
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """
    Accumulate dX from a streamed logits tile.

    dlogits_{i,v} = grad_row[i] * ( 1[v==y_i]*g_t(i) - p(i,v)*g(i,v) )
      where p(i,v) = softmax(clamp(logits_i[v], ±softcap))
            g(i,v) = 1 if |raw logit| <= softcap (or softcap<=0) else 0
            g_t(i) = g(i, y_i)

    Then: dX[i,:] += sum_v dlogits_{i,v} * W[v,:]
    """
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_m = offs_m < N
    mask_k = offs_k < K

    # Per-row data
    grad_row = tl.load(GRAD_ROW + offs_m * STR_GR,  mask=mask_m, other=0.).to(tl.float32)
    lse      = tl.load(LSE      + offs_m * STR_LSE, mask=mask_m, other=0.).to(tl.float32)
    y        = tl.load(Y        + offs_m * STR_Y,   mask=mask_m, other=-1).to(tl.int32)

    # Local accumulator for this [Mblock, Kblock]
    dx = tl.zeros([BLOCK_M, BLOCK_K], dtype=tl.float32)

    offs_n_base = tl.arange(0, BLOCK_N)
    for n0 in range(0, C, BLOCK_N):
        offs_n = n0 + offs_n_base
        mask_n = offs_n < C
        valid  = mask_m[:, None] & mask_n[None, :]

        # Load logits tile rows -> fp32
        tile = tl.load(
            LOGITS + offs_m[:, None] * STR_LM + offs_n[None, :] * STR_LN,
            mask=valid,
            other=0.0
        ).to(tl.float32)

        # Add bias if present
        if HAS_BIAS and STR_B != 0:
            b_tile = tl.load(BIAS + (V0 + offs_n) * STR_B, mask=mask_n, other=0.0).to(tl.float32)
            tile = tile + b_tile[None, :]

        # Save unclamped logits for gate; clamp for probabilities
        raw = tile
        if softcap > 0:
            tile = tl.maximum(tl.minimum(tile, softcap), -softcap)

        # probabilities under clamped logits
        p = tl.exp(tile - lse[:, None])

        # derivative of clamp: shape-safe (always [BLOCK_M, BLOCK_N])
        inside = tl.where(
            softcap > 0,
            ((raw >= -softcap) & (raw <= softcap)).to(tl.float32),
            1.0
        )

        # +1 at target column (local to this tile), also gated by clamp
        tgt_local = y - V0
        is_tgt = (offs_n[None, :].to(tl.int32) == tgt_local[:, None])
        plus = is_tgt.to(tl.float32) * inside

        # dlogits for this tile, zero out invalid lanes explicitly
        dlogits = (plus - p * inside) * grad_row[:, None]
        dlogits = tl.where(valid, dlogits, 0.0)

        # Load W submatrix rows for this tile (Cblock x Kblock)
        w_sub = tl.load(
            W + (V0 + offs_n)[:, None] * STR_WV + offs_k[None, :] * STR_WK,
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0
        ).to(tl.float32)

        # Accumulate: dx += dlogits @ w_sub   -> [Mblock, Kblock]
        dx += tl.dot(dlogits, w_sub)

    # Accumulate into DX
    out_ptr = DX + offs_m[:, None] * STR_DXM + offs_k[None, :] * STR_DXK
    old = tl.load(out_ptr, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
    tl.store(out_ptr, old + dx, mask=mask_m[:, None] & mask_k[None, :])


# -------------------------
# Backward from streamed tiles: accumulate dW and dB
# -------------------------
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 64,  'num_warps': 4, 'num_stages': 2}),
        triton.Config({'BLOCK_M':  64, 'BLOCK_N': 128, 'BLOCK_K': 64,  'num_warps': 4, 'num_stages': 2}),
        triton.Config({'BLOCK_M':  64, 'BLOCK_N':  64, 'BLOCK_K': 128, 'num_warps': 4, 'num_stages': 2}),
    ],
    key=[],
)
@triton.jit
def bwd_dwdb_from_tile(
    LOGITS,       # [N, C] (tile) bf16/fp16/fp32  (row-major)
    X,            # [N, K] bf16/fp16/fp32
    BIAS,         # [V] or dummy
    Y,            # [N] int32
    LSE,          # [N] fp32
    GRAD_ROW,     # [N] fp32
    DW,           # [V, K] fp32 (in/out): we write only rows [V0:V0+C)
    DB,           # [V] fp32 (in/out):   we write only entries [V0:V0+C)
    V0: tl.int32, # starting vocab index for this tile
    N:  tl.int32, # rows
    C:  tl.int32, # columns in this tile
    K:  tl.int32, # hidden dim
    STR_LM: tl.int32, STR_LN: tl.int32,     # LOGITS strides
    STR_XM: tl.int32, STR_XK: tl.int32,     # X strides
    STR_B:  tl.int32,                       # BIAS stride (0 if none)
    STR_Y:  tl.int32, STR_LSE: tl.int32, STR_GR: tl.int32,  # 1D strides
    STR_DWV: tl.int32, STR_DWK: tl.int32,   # DW strides
    STR_DB:  tl.int32,                      # DB stride
    softcap: tl.float32,                    # 0 => disabled
    HAS_BIAS: tl.constexpr,                 # compile-time switch
    HAS_DB:  tl.constexpr,                  # compile-time switch (store DB?)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """
    Accumulate dW and dB from a streamed logits tile.

    For vocab rows v in [V0, V0+C):
      dW[v,:] += sum_i dlogits_{i,v} * X[i,:]
      dB[v]   += sum_i dlogits_{i,v}
    """
    pid_n = tl.program_id(0)  # over columns within this tile
    pid_k = tl.program_id(1)  # over hidden dim

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_n = offs_n < C
    mask_k = offs_k < K

    # local accumulators (for this [Nblock, Kblock] slice)
    dw = tl.zeros([BLOCK_N, BLOCK_K], dtype=tl.float32)
    db = tl.zeros([BLOCK_N], dtype=tl.float32)

    offs_m_base = tl.arange(0, BLOCK_M)
    for m0 in range(0, N, BLOCK_M):
        offs_m = m0 + offs_m_base
        mask_m = offs_m < N
        valid  = mask_m[:, None] & mask_n[None, :]

        # Load logits tile [Mblock, Nblock]
        tile = tl.load(
            LOGITS + offs_m[:, None] * STR_LM + offs_n[None, :] * STR_LN,
            mask=valid,
            other=0.0
        ).to(tl.float32)

        if HAS_BIAS and STR_B != 0:
            b_tile = tl.load(BIAS + (V0 + offs_n) * STR_B, mask=mask_n, other=0.0).to(tl.float32)
            tile = tile + b_tile[None, :]

        raw = tile
        if softcap > 0:
            tile = tl.maximum(tl.minimum(tile, softcap), -softcap)

        lse = tl.load(LSE + offs_m * STR_LSE, mask=mask_m, other=0.).to(tl.float32)
        p   = tl.exp(tile - lse[:, None])

        # clamp derivative gate (shape-safe)
        inside = tl.where(
            softcap > 0,
            ((raw >= -softcap) & (raw <= softcap)).to(tl.float32),
            1.0
        )

        # per-row grads and targets
        grow = tl.load(GRAD_ROW + offs_m * STR_GR, mask=mask_m, other=0.).to(tl.float32)
        y    = tl.load(Y        + offs_m * STR_Y,  mask=mask_m, other=-1).to(tl.int32)

        is_tgt = ((V0 + offs_n)[None, :].to(tl.int32) == y[:, None])
        plus = is_tgt.to(tl.float32) * inside

        # dlogits for this tile, mask invalid lanes
        dlogits = (plus - p * inside) * grow[:, None]
        dlogits = tl.where(valid, dlogits, 0.0)

        # Accumulate db over rows
        db += tl.sum(dlogits, axis=0)

        # Load X submatrix [Mblock, Kblock]
        x_sub = tl.load(
            X + offs_m[:, None] * STR_XM + offs_k[None, :] * STR_XK,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0
        ).to(tl.float32)

        # Accumulate dW:
        # Accumulate dW using GEMM-style contraction across the M dimension:
        # dw[Nblock, Kblock] += (dlogits[Mblock, Nblock]^T) @ (x_sub[Mblock, Kblock])
        # Avoid 3-D broadcasts; let Triton lower this as a fast matmul tile.
        dw += tl.dot(tl.trans(dlogits), x_sub)
        # alternative: dw += tl.sum(dlogits[:, :, None] * x_sub[:, None, :], axis=0)

    # Store DW rows [V0+offs_n], cols [offs_k]
    dw_ptr = DW + (V0 + offs_n)[:, None] * STR_DWV + offs_k[None, :] * STR_DWK
    tl.store(dw_ptr, dw, mask=mask_n[:, None] & mask_k[None, :])

    # Store DB exactly once per vocab row (pid_k == 0)
    if HAS_DB and STR_DB != 0:
        if pid_k == 0:
            db_ptr = DB + (V0 + offs_n) * STR_DB
            tl.store(db_ptr, db, mask=mask_n)
