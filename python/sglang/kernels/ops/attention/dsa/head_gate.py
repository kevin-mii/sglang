import torch
import triton
import triton.language as tl


# ROWS is not specialized: one compile serves every decode / verify batch size
@triton.jit(do_not_specialize=["ROWS"])
def _indexer_q_quant_head_gate_kernel(
    Q,
    G,
    Q8,
    W,
    ROWS,
    HEADS: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    GATE_SCALE: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    # Keep act_quant's arithmetic and the BF16 gate rounding point unchanged.
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, 128)
    q = tl.load(
        Q + rows[:, None] * 128 + cols[None, :], rows[:, None] < ROWS, other=0
    ).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(q), 1), 1e-4)
    scale = amax * (1.0 / 448.0)
    if ROUND_SCALE:
        scale = tl.exp2(tl.ceil(tl.log2(scale)))
    quant = tl.minimum(tl.maximum(q / scale[:, None], -448.0), 448.0)
    tl.store(Q8 + rows[:, None] * 128 + cols[None, :], quant, rows[:, None] < ROWS)
    gate = tl.load(
        G + rows // HEADS * GATE_STRIDE + rows % HEADS, rows < ROWS, other=0
    ).to(tl.float32)
    gate = (gate * GATE_SCALE).to(tl.bfloat16).to(tl.float32)
    tl.store(W + rows, gate * scale * SOFTMAX_SCALE, rows < ROWS)


def indexer_q_quant_head_gate(
    query: torch.Tensor,
    gate: torch.Tensor,
    softmax_scale: float,
    scale_fmt: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Kimi's no-RoPE indexer Q quantization and BF16 head-gate scaling.

    Equivalent to act_quant(query, 128, scale_fmt), followed by
    float(bf16(gate * heads**-0.5)) * q_scale * softmax_scale.
    Query is contiguous [tokens, heads, 128]; gate may have a padded row stride.
    """
    assert query.is_cuda and query.dtype == torch.bfloat16
    assert query.ndim == 3 and query.shape[-1] == 128 and query.is_contiguous()
    tokens, heads, _ = query.shape
    assert gate.shape == (tokens, heads) and gate.stride(-1) == 1
    assert gate.device == query.device and gate.dtype == torch.bfloat16
    q8 = torch.empty_like(query, dtype=torch.float8_e4m3fn)
    weights = torch.empty((tokens, heads, 1), device=query.device, dtype=torch.float32)
    if tokens:
        _indexer_q_quant_head_gate_kernel[(triton.cdiv(tokens * heads, 32),)](
            query,
            gate,
            q8,
            weights,
            tokens * heads,
            heads,
            gate.stride(0),
            heads**-0.5,
            softmax_scale,
            scale_fmt is not None,
            32,
            num_stages=0 if scale_fmt is not None else 2,
        )
    return q8, weights


@triton.jit(do_not_specialize=["ROWS"])
def _indexer_head_gate_kernel(
    G,
    W,
    ROWS,
    HEADS: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    GATE_SCALE: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    gate = tl.load(
        G + rows // HEADS * GATE_STRIDE + rows % HEADS, rows < ROWS, other=0
    ).to(tl.float32)
    gate = (gate * GATE_SCALE).to(tl.bfloat16).to(tl.float32)
    tl.store(W + rows, gate * SOFTMAX_SCALE, rows < ROWS)


def indexer_head_gate(gate: torch.Tensor, softmax_scale: float) -> torch.Tensor:
    """BF16 head-gate scaling for an indexer whose query carries no scale.

    Equivalent to float(bf16(gate * heads**-0.5)).unsqueeze(-1) * softmax_scale.
    Gate is [tokens, heads] and may have a padded row stride.
    """
    assert gate.is_cuda and gate.dtype == torch.bfloat16
    assert gate.ndim == 2 and gate.stride(-1) == 1
    tokens, heads = gate.shape
    weights = torch.empty((tokens, heads, 1), device=gate.device, dtype=torch.float32)
    if tokens:
        _indexer_head_gate_kernel[(triton.cdiv(tokens * heads, 256),)](
            gate,
            weights,
            tokens * heads,
            heads,
            gate.stride(0),
            heads**-0.5,
            softmax_scale,
            256,
        )
    return weights


@triton.jit(do_not_specialize=["ROWS", "TOKENS", "NQ_BLOCKS"])
def _indexer_front_kernel(
    Q,
    G,
    Q8,
    W,
    ROWS,
    K,
    KW,
    KB,
    SLOT,
    CACHE_Q,
    CACHE_S,
    k_stride,
    eps,
    TOKENS,
    NQ_BLOCKS,
    HEADS: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    GATE_SCALE: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    TOK_STRIDE: tl.constexpr,
):
    # _indexer_q_quant_head_gate_kernel on the first NQ_BLOCKS programs,
    # _index_k_norm_store_kernel (one token each) on the rest; the arithmetic of
    # each is copied unchanged.
    pid = tl.program_id(0)
    if pid < NQ_BLOCKS:
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.arange(0, 128)
        q = tl.load(
            Q + rows[:, None] * 128 + cols[None, :], rows[:, None] < ROWS, other=0
        ).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(q), 1), 1e-4)
        scale = amax * (1.0 / 448.0)
        if ROUND_SCALE:
            scale = tl.exp2(tl.ceil(tl.log2(scale)))
        quant = tl.minimum(tl.maximum(q / scale[:, None], -448.0), 448.0)
        tl.store(Q8 + rows[:, None] * 128 + cols[None, :], quant, rows[:, None] < ROWS)
        gate = tl.load(
            G + rows // HEADS * GATE_STRIDE + rows % HEADS, rows < ROWS, other=0
        ).to(tl.float32)
        gate = (gate * GATE_SCALE).to(tl.bfloat16).to(tl.float32)
        tl.store(W + rows, gate * scale * SOFTMAX_SCALE, rows < ROWS)
    else:
        t = pid - NQ_BLOCKS
        slot = tl.load(SLOT + t)
        if slot >= 0:
            cols = tl.arange(0, D)
            x = tl.load(K + t * k_stride + cols).to(tl.float32)[None, :]
            mean = tl.sum(x, axis=1) / D
            xbar = x - mean[:, None]
            var = tl.sum(xbar * xbar, axis=1) / D
            rstd = tl.rsqrt(var + eps)
            w = tl.load(KW + cols).to(tl.float32)
            b = tl.load(KB + cols).to(tl.float32)
            y = (x - mean[:, None]) * rstd[:, None] * w[None, :] + b[None, :]
            y = y.to(tl.bfloat16).to(tl.float32)
            amax = tl.max(tl.abs(y), axis=1)
            scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(amax, 1e-4) / 448.0)))
            q = tl.clamp(y / scale[:, None], -448.0, 448.0).to(CACHE_Q.dtype.element_ty)
            slot = slot.to(tl.int64)
            page_base = (slot // PAGE) * (PAGE * TOK_STRIDE)
            tok = slot % PAGE
            dst = (
                page_base
                + (tok // 16) * (16 * D)
                + (cols // 16) * 256
                + (tok % 16) * 16
                + cols % 16
            )
            tl.store(CACHE_Q + dst[None, :], q)
            tl.store(
                CACHE_S + (page_base + PAGE * D + tok * 4) // 4 + tl.arange(0, 1),
                scale,
            )


def indexer_front(
    query: torch.Tensor,
    gate: torch.Tensor,
    softmax_scale: float,
    scale_fmt: str | None,
    key: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    eps: float,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``index_k_norm_store`` and ``indexer_q_quant_head_gate`` in one launch;
    same arguments, same outputs, same cache bytes."""
    assert query.is_cuda and query.dtype == torch.bfloat16
    assert query.ndim == 3 and query.shape[-1] == 128 and query.is_contiguous()
    tokens, heads, _ = query.shape
    assert gate.shape == (tokens, heads) and gate.stride(-1) == 1
    assert gate.device == query.device and gate.dtype == torch.bfloat16
    ktok, d = key.shape
    assert d == 128 and key.dtype == torch.bfloat16 and key.stride(-1) == 1
    assert norm_weight.dtype == torch.float32 and norm_bias.dtype == torch.float32
    q8 = torch.empty_like(query, dtype=torch.float8_e4m3fn)
    weights = torch.empty((tokens, heads, 1), device=query.device, dtype=torch.float32)
    nq = triton.cdiv(tokens * heads, 32)
    if nq + ktok == 0:
        return q8, weights
    flat = kv_cache.reshape(-1)
    _indexer_front_kernel[(nq + ktok,)](
        query,
        gate,
        q8,
        weights,
        tokens * heads,
        key,
        norm_weight,
        norm_bias,
        slot_mapping,
        flat,
        flat.view(torch.uint8).view(torch.float32),
        key.stride(0),
        eps,
        ktok,
        nq,
        heads,
        gate.stride(0),
        heads**-0.5,
        softmax_scale,
        scale_fmt is not None,
        32,
        D=128,
        PAGE=64,
        TOK_STRIDE=132,
        num_stages=0 if scale_fmt is not None else 2,
    )
    return q8, weights
