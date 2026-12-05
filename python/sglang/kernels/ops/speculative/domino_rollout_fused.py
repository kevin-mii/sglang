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
):
    pid = tl.program_id(0)
    r = tl.arange(0, BM)
    rmask = r < rows
    c = tl.arange(0, WIDTH)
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
