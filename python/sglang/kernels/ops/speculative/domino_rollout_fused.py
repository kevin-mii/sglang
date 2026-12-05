"""The Domino corrector rollout's dense steps in fewer launches.

A corrector block (``sglang.srt.speculative.domino_corrector``) is, per slot,
RMSNorm -> GEMM -> history attention -> out-projection residual, RMSNorm -> GEMM
-> context attention -> out-projection residual, RMSNorm -> gate/up GEMM -> SiLU
and mul -> down-projection residual: twelve launches on a few rows. Here a block
is six: ``corrector_stage`` runs an out-projection residual (every program
recomputes the whole, small, row update and program 0 stores it), the next
RMSNorm and a column tile of the next GEMM, with the SiLU-and-mul as an epilogue;
``corrector_residual`` is the down projection. The two attentions are unchanged.

Rounding follows the rollout: products and sums accumulate in FP32 and round to
the activation dtype where the unfused ops store; only the GEMM summation order
differs from the BLAS route (default-off flag; drafts only).
"""

import torch
import triton
import triton.language as tl

MAX_ROWS = 16


@triton.jit
def _stage_kernel(
    X,  # [rows, WIDTH] the stream before the residual
    RES_IN,  # [rows, KR] the out-projection input
    W_RES,  # [KR, WIDTH] input-major
    X_OUT,  # [rows, WIDTH] the stream after the residual (program 0 stores)
    NORM_W,  # [WIDTH]
    W_OUT,  # [WIDTH, NOUT] input-major
    OUT,  # [rows, NOUT] (or [rows, NOUT // 2] with ACT)
    rows,
    EPS: tl.constexpr,
    WIDTH: tl.constexpr,
    KR: tl.constexpr,
    NOUT: tl.constexpr,
    TN: tl.constexpr,
    BK: tl.constexpr,
    HAS_RES: tl.constexpr,
    ACT: tl.constexpr,
    BM: tl.constexpr,
    TOK=None,  # with HAS_GATHER: [vocab, WIDTH] token table
    PREV=None,  # [batch] token ids
    SLOT_IN=None,  # request b, stream s at SLOT_IN + b * sb + s * ss
    sb=0,
    ss=0,
    HAS_GATHER: tl.constexpr = False,
):
    pid = tl.program_id(0)
    r = tl.arange(0, BM)
    rmask = r < rows
    c = tl.arange(0, WIDTH)
    if HAS_GATHER:
        # streams = token_inputs[previous][:, None] + slot_inputs[:, i]; program 0
        # stores them to X
        b = r // 2
        prev = tl.load(PREV + b, mask=rmask, other=0).to(tl.int64)
        tok = tl.load(
            TOK + prev[:, None] * WIDTH + c[None, :], mask=rmask[:, None], other=0.0
        )
        add = tl.load(
            SLOT_IN + b[:, None] * sb + (r % 2)[:, None] * ss + c[None, :],
            mask=rmask[:, None],
            other=0.0,
        )
        x = (tok.to(tl.float32) + add.to(tl.float32)).to(X.dtype.element_ty)
        if pid == 0:
            tl.store(X + r[:, None] * WIDTH + c[None, :], x, mask=rmask[:, None])
    else:
        x = tl.load(X + r[:, None] * WIDTH + c[None, :], mask=rmask[:, None], other=0.0)
    if HAS_RES:
        acc = tl.zeros([BM, WIDTH], tl.float32)
        for k0 in range(0, KR, BK):
            k = k0 + tl.arange(0, BK)
            a = tl.load(
                RES_IN + r[:, None] * KR + k[None, :], mask=rmask[:, None], other=0.0
            )
            w = tl.load(W_RES + k[:, None] * WIDTH + c[None, :])
            acc = tl.dot(a, w, acc)
        # addmm_: the product and the stream summed in FP32, rounded once
        x = (acc + x.to(tl.float32)).to(X_OUT.dtype.element_ty)
        if pid == 0:
            tl.store(X_OUT + r[:, None] * WIDTH + c[None, :], x, mask=rmask[:, None])
    # rmsnorm_fp32
    xf = x.to(tl.float32)
    inv = tl.rsqrt(tl.sum(xf * xf, axis=1) / WIDTH + EPS)
    nw = tl.load(NORM_W + c).to(tl.float32)
    xn = ((xf * inv[:, None]) * nw[None, :]).to(X.dtype.element_ty)
    n = pid * TN + tl.arange(0, TN)
    if ACT:
        half: tl.constexpr = NOUT // 2
        g = tl.dot(xn, tl.load(W_OUT + c[:, None] * NOUT + n[None, :]))
        u = tl.dot(xn, tl.load(W_OUT + c[:, None] * NOUT + (half + n)[None, :]))
        g = g.to(OUT.dtype.element_ty).to(tl.float32)
        u = u.to(OUT.dtype.element_ty).to(tl.float32)
        h = g / (1.0 + tl.exp(-g)) * u
        tl.store(
            OUT + r[:, None] * half + n[None, :],
            h.to(OUT.dtype.element_ty),
            mask=rmask[:, None],
        )
    else:
        o = tl.dot(xn, tl.load(W_OUT + c[:, None] * NOUT + n[None, :]))
        tl.store(
            OUT + r[:, None] * NOUT + n[None, :],
            o.to(OUT.dtype.element_ty),
            mask=rmask[:, None],
        )


@triton.jit
def _residual_kernel(
    X,  # [rows, WIDTH], updated in place: each program owns a column tile
    H,  # [rows, KR]
    W,  # [KR, WIDTH] input-major
    rows,
    WIDTH: tl.constexpr,
    KR: tl.constexpr,
    TN: tl.constexpr,
    BK: tl.constexpr,
    BM: tl.constexpr,
):
    pid = tl.program_id(0)
    r = tl.arange(0, BM)
    rmask = r < rows
    n = pid * TN + tl.arange(0, TN)
    acc = tl.zeros([BM, TN], tl.float32)
    for k0 in range(0, KR, BK):
        k = k0 + tl.arange(0, BK)
        a = tl.load(H + r[:, None] * KR + k[None, :], mask=rmask[:, None], other=0.0)
        acc = tl.dot(a, tl.load(W + k[:, None] * WIDTH + n[None, :]), acc)
    ptr = X + r[:, None] * WIDTH + n[None, :]
    x = tl.load(ptr, mask=rmask[:, None], other=0.0).to(tl.float32)
    tl.store(ptr, (acc + x).to(X.dtype.element_ty), mask=rmask[:, None])


def covered(x: torch.Tensor) -> bool:
    """Rows and widths the fused steps take."""
    rows, width = x.shape
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and 0 < rows <= MAX_ROWS
        and width >= 64
        and width & (width - 1) == 0
    )


def corrector_stage(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    w_out: torch.Tensor,
    *,
    res_in: torch.Tensor | None = None,
    w_res: torch.Tensor | None = None,
    x_out: torch.Tensor | None = None,
    act: bool = False,
    gather: tuple | None = None,
) -> torch.Tensor:
    """[x_out = x + res_in @ w_res], then rmsnorm(x_out) @ w_out (SiLU-and-mul of
    its two halves with ``act``). Weights are input-major and contiguous."""
    rows, width = x.shape
    nout = w_out.shape[1]
    assert w_out.shape[0] == width and w_out.is_contiguous()
    out_cols = nout // 2 if act else nout
    out = x.new_empty((rows, out_cols))
    has_res = res_in is not None
    if has_res:
        assert x_out is not None and x_out is not x and w_res.is_contiguous()
        assert res_in.is_contiguous() and w_res.shape == (res_in.shape[1], width)
    tn = 32 if act else 64
    assert out_cols % tn == 0
    gather_kw = {}
    if gather is not None:
        # (token_table [vocab, width], previous [batch], slot_inputs [batch, 2, width]):
        # x is written with their gather-and-add instead of read
        assert not has_res
        table, previous, slot_in = gather
        assert table.is_contiguous() and slot_in.stride(-1) == 1
        assert table.dtype == x.dtype == slot_in.dtype
        gather_kw = dict(
            TOK=table,
            PREV=previous,
            SLOT_IN=slot_in,
            sb=slot_in.stride(0),
            ss=slot_in.stride(1),
            HAS_GATHER=True,
        )
    _stage_kernel[(out_cols // tn,)](
        x,
        res_in if has_res else x,
        w_res if has_res else w_out,
        x_out if has_res else x,
        norm_weight,
        w_out,
        out,
        rows,
        EPS=eps,
        WIDTH=width,
        KR=res_in.shape[1] if has_res else 64,
        NOUT=nout,
        TN=tn,
        BK=64,
        HAS_RES=has_res,
        ACT=act,
        BM=MAX_ROWS,
        **gather_kw,
        num_warps=4,
    )
    return out


def corrector_residual(x: torch.Tensor, h: torch.Tensor, w: torch.Tensor) -> None:
    """x += h @ w in place (addmm_'s single rounding); w input-major."""
    rows, width = x.shape
    assert w.shape == (h.shape[1], width) and w.is_contiguous() and h.is_contiguous()
    tn = 32
    _residual_kernel[(width // tn,)](
        x, h, w, rows, WIDTH=width, KR=h.shape[1], TN=tn, BK=64, BM=MAX_ROWS,
        num_warps=4,
    )  # fmt: skip


@triton.jit
def _head_correction_kernel(
    S,  # [batch, 2, WIDTH] streams (activation dtype); stream 1 is read
    NORM_W,  # [WIDTH]
    HP,  # hidden_part slot row: request b at HP + b * hp_stride, [EMB] FP32
    hp_stride,
    WT,  # state_t[k, e] at WT + k * wt_k + e * wt_e, FP32
    wt_k,
    wt_e,
    OUT,  # [batch, EMB] FP32
    EPS: tl.constexpr,
    WIDTH: tl.constexpr,
    EMB: tl.constexpr,
    TE: tl.constexpr,
):
    # silu(hidden_part + rmsnorm_fp32(streams[:, 1].float()) @ state_t): the
    # output head's correction for one request and a tile of its columns.
    b = tl.program_id(0)
    e = tl.program_id(1) * TE + tl.arange(0, TE)
    c = tl.arange(0, WIDTH)
    x = tl.load(S + (b * 2 + 1) * WIDTH + c).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + EPS)
    state = (x * inv) * tl.load(NORM_W + c).to(tl.float32)
    w = tl.load(WT + c[:, None] * wt_k + e[None, :] * wt_e)
    pre = tl.load(HP + b * hp_stride + e) + tl.sum(state[:, None] * w, axis=0)
    tl.store(OUT + b * EMB + e, pre / (1.0 + tl.exp(-pre)))


def corrector_head_correction(
    streams: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hidden_part_slot: torch.Tensor,
    state_t: torch.Tensor,
) -> torch.Tensor:
    """SiLU(hidden_part_slot + rmsnorm_fp32(streams[:, 1].float()) @ state_t), [batch,
    emb] FP32: the output head's correction input, one launch."""
    bs, _, width = streams.shape
    emb = state_t.shape[1]
    assert streams.is_contiguous() and state_t.dtype == torch.float32
    assert hidden_part_slot.dtype == torch.float32 and hidden_part_slot.stride(-1) == 1
    out = torch.empty((bs, emb), dtype=torch.float32, device=streams.device)
    te = 64 if emb % 64 == 0 else emb
    _head_correction_kernel[(bs, emb // te)](
        streams, norm_weight, hidden_part_slot, hidden_part_slot.stride(0),
        state_t, state_t.stride(0), state_t.stride(1), out,
        EPS=eps, WIDTH=width, EMB=emb, TE=te, num_warps=4,
    )  # fmt: skip
    return out
