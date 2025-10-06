"""
Forward pass Triton kernels for GRPO computation.

These kernels implement the forward pass of the GRPO algorithm:
1. Online log-sum-exp reduction with target gathering
2. GRPO loss finalization
"""

import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64,  'num_warps': 4, 'num_stages': 2}),
        triton.Config({'BLOCK_M':  64, 'BLOCK_N': 128, 'num_warps': 4, 'num_stages': 2}),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 32,  'num_warps': 4, 'num_stages': 2}),
    ],
    key=[]
)
@triton.jit
def reduce_chunk_online_lse(
    LOGITS,       # [N, C] bf16/fp16 (row-major)
    M, S, Z,      # [N] fp32 (in/out)
    Y,            # [N] int32 (global target ids)
    BIAS,         # [V] fp32/bf16/fp16 OR dummy (if HAS_BIAS=False)
    V0: tl.int32, # starting vocab index for this chunk
    N: tl.int32,  # rows (kept tokens)
    C: tl.int32,  # columns in this chunk
    STR_LM: tl.int32, STR_LN: tl.int32,  # strides for LOGITS
    STR_B: tl.int32,                      # stride for BIAS (0 if none)
    softcap: tl.float32,                  # 0 => disabled
    HAS_BIAS: tl.constexpr,               # compile-time switch
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    Online log-sum-exp reduction with target gathering and optional bias.
    
    This kernel processes a chunk of the vocabulary and updates the online LSE state.
    It also gathers logits for target tokens and applies optional bias terms.
    
    Args:
        LOGITS: Input logits tensor [N, C] in bf16/fp16 format
        M, S, Z: Online LSE state tensors [N] in fp32
        Y: Target token IDs [N] in int32
        BIAS: Optional bias terms [V] (dummy if HAS_BIAS=False)
        V0: Starting vocabulary index for this chunk
        N: Number of valid rows (kept tokens)
        C: Number of columns in this chunk
        STR_LM, STR_LN: Strides for LOGITS tensor
        STR_B: Stride for BIAS tensor (0 if no bias)
        softcap: Softcap value for logit clamping (0 to disable)
        HAS_BIAS: Compile-time flag for bias presence
        BLOCK_M, BLOCK_N: Block sizes for computation
    """
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < N

    # Load current online-LSE state for these rows
    m = tl.load(M + offs_m, mask=mask_m, other=-float('inf')).to(tl.float32)
    s = tl.load(S + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    z = tl.load(Z + offs_m, mask=mask_m, other=0.0).to(tl.float32)

    # Per-row target gather for this chunk (global -> local column)
    tgt = tl.load(Y + offs_m, mask=mask_m, other=-1).to(tl.int32)
    col = tgt - V0
    in_chunk = (col >= 0) & (col < C)

    # Gather logits at [row, col] directly from LOGITS
    ptr_t = LOGITS + offs_m * STR_LM + col * STR_LN
    z_add = tl.load(ptr_t, mask=mask_m & in_chunk, other=0.0).to(tl.float32)

    if HAS_BIAS and STR_B != 0:
        b_row = tl.load(BIAS + (V0 + col) * STR_B, mask=mask_m & in_chunk, other=0.0).to(tl.float32)
        z_add += b_row

    if softcap > 0:
        z_add = tl.maximum(tl.minimum(z_add, softcap), -softcap)

    # Sweep columns of this chunk in BLOCK_N tiles, update (m, s)
    offs_n_base = tl.arange(0, BLOCK_N)
    for n0 in range(0, C, BLOCK_N):
        offs_n = n0 + offs_n_base
        mask_n = offs_n < C

        # Load tile from bf16/fp16 -> fp32
        tile = tl.load(
            LOGITS + offs_m[:, None] * STR_LM + offs_n[None, :] * STR_LN,
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0
        ).to(tl.float32)

        if HAS_BIAS and STR_B != 0:
            b_tile = tl.load(BIAS + (V0 + offs_n) * STR_B, mask=mask_n, other=0.0).to(tl.float32)
            tile = tile + b_tile[None, :]

        if softcap > 0:
            tile = tl.maximum(tl.minimum(tile, softcap), -softcap)

        row_max = tl.max(tile, axis=1)
        new_m = tl.maximum(m, row_max)
        s = s * tl.exp(m - new_m) + tl.sum(tl.exp(tile - new_m[:, None]), axis=1)
        m = new_m

    z = z + z_add

    tl.store(M + offs_m, m, mask=mask_m)
    tl.store(S + offs_m, s, mask=mask_m)
    tl.store(Z + offs_m, z, mask=mask_m)


@triton.autotune(
    configs=[
        triton.Config({'BLOCK': 256, 'num_warps': 4, 'num_stages': 1}),
        triton.Config({'BLOCK': 512, 'num_warps': 8, 'num_stages': 1}),
    ],
    key=[]
)
@triton.jit
def finalize_grpo_1d(
    M, S, Z, OLD, ADV, OUT,
    N: tl.int32,
    eps_lo: tl.float32, eps_hi: tl.float32,
    delta: tl.float32, use_delta: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """
    Finalize GRPO computation with clipping and advantage weighting.
    
    This kernel computes the final GRPO loss by:
    1. Converting online LSE state to log probabilities
    2. Computing probability ratios with old policy
    3. Applying GRPO clipping with epsilon bounds
    4. Weighting by advantages
    
    Args:
        M, S, Z: Online LSE state tensors [N] in fp32
        OLD: Old policy log probabilities [N] in fp32
        ADV: Advantages [N] in fp32  
        OUT: Output loss values [N] in fp32
        N: Number of valid tokens
        eps_lo, eps_hi: GRPO epsilon bounds for clipping
        delta: Optional delta parameter for additional clipping
        use_delta: Whether to use delta clipping
        BLOCK: Block size for computation
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N

    m = tl.load(M + offs, mask=mask, other=-float('inf'))
    s = tl.load(S + offs, mask=mask, other=0.0)
    z = tl.load(Z + offs, mask=mask, other=0.0)
    old = tl.load(OLD + offs, mask=mask, other=0.0)
    adv = tl.load(ADV + offs, mask=mask, other=0.0)

    lse  = m + tl.log(s + 1e-20)
    logp = z - lse

    # Probability ratio and clipping
    ratio = tl.clamp(logp - old, -10.0, 10.0)
    c1    = tl.exp(ratio)
    c2    = tl.clamp(c1, 1.0 - eps_lo, 1.0 + eps_hi)

    # Optional two-sided cap (delta) on the ratio branch
    c1_eff = tl.clamp(c1, 0.0, delta) if use_delta else c1
    v1 = c1_eff * adv
    v2 = c2     * adv

    # PPO/GRPO objective:
    #  - if adv >= 0:  use min(v1, v2)
    #  - if adv <  0:  use max(v1, v2)
    chosen = tl.where(adv >= 0.0, tl.minimum(v1, v2), tl.maximum(v1, v2))
    loss   = -chosen

    tl.store(OUT + offs, loss, mask=mask)
