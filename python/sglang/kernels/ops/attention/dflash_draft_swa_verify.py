"""Split-KV, GQA-packed sliding-window attention for the DFlash draft block.

All q heads sharing a KV head are packed into one tile, and the window is split
across programs whose partials are merged with a log-sum-exp combine (which
also runs the causal block-block part). Masking matches ``extend_attention_fwd``
with ``SLIDING_WINDOW_SIZE = W`` and ``IS_CAUSAL``: query row l of a request
with P window keys sees prefix key n iff ``P + l <= n + W``, block key j iff
``j <= l``. Results equal it up to fp32 summation order.

``draft_swa_verify_fwd`` is the GQA kernel (a BF16 cache, power-of-two tiles and
head dims). ``draft_swa_packed_fwd`` and ``draft_swa_window_partial_fwd`` (below)
serve one shared KV head of any head count over an FP8 or BF16 cache with a
two-part qk dim: the absorbed-MLA draft of Kimi-K3.1, without and under DCP.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_hip

_IS_HIP = is_hip()
_AMD_KW = {"waves_per_eu": 2, "matrix_instr_nonkdim": 16} if _IS_HIP else {}


@triton.jit
def _draft_swa_stage1(
    Q,  # [T, Hq, D] (strided)
    K_Ext,  # [T, Hkv, D] (strided) block keys
    V_Ext,
    stride_kt,
    stride_kht,
    stride_vt,
    stride_vht,
    K_Buffer,  # [slots, Hkv, D]
    V_Buffer,  # [slots, Hkv, Dv]
    qo_indptr,
    kv_indptr,
    kv_indices,
    Att_Out,  # [BS, Hq, N_SPLITS, L_PAD, Dv] fp32
    Att_Lse,  # [BS, Hq, N_SPLITS, L_PAD] fp32
    sm_scale,
    stride_qt,
    stride_qh,
    stride_kbs,
    stride_kh,
    stride_vbs,
    stride_vh,
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    SLIDING_WINDOW: tl.constexpr,
    G: tl.constexpr,
    L_PAD: tl.constexpr,
    N_SPLITS: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    LB: tl.constexpr,
):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    s = tl.program_id(2)
    R: tl.constexpr = G * L_PAD

    offs_r = tl.arange(0, R)
    row_l = offs_r % L_PAD
    row_h = kvh * G + offs_r // L_PAD
    offs_d = tl.arange(0, D)
    offs_dv = tl.arange(0, DV)

    q_start = tl.load(qo_indptr + b)
    l_ext = tl.load(qo_indptr + b + 1) - q_start
    mask_r = row_l < l_ext
    kv_start = tl.load(kv_indptr + b)
    P = tl.load(kv_indptr + b + 1) - kv_start

    n_start = 0
    if SLIDING_WINDOW > 0:
        # Keys below P - W are invisible to every row (row 0 sees n >= P - W),
        # so only the last min(P, W) keys are split across programs.
        n_start = tl.maximum(P - SLIDING_WINDOW, 0)
    per_split = tl.cdiv(tl.cdiv(P - n_start, N_SPLITS), BLOCK_N) * BLOCK_N
    n_lo = n_start + per_split * s
    n_hi = tl.minimum(n_lo + per_split, P)

    m_i = tl.zeros([R], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([R], dtype=tl.float32)
    acc = tl.zeros([R, DV], dtype=tl.float32)

    if s == N_SPLITS:
        # Extra split: causal block-block attention (keys = the L block tokens).
        q = tl.load(
            Q
            + (q_start + row_l)[:, None] * stride_qt
            + row_h[:, None] * stride_qh
            + offs_d[None, :],
            mask=mask_r[:, None],
            other=0.0,
        )
        offs_j = tl.arange(0, LB)
        mask_j = offs_j < l_ext
        ke = tl.load(
            K_Ext
            + (q_start + offs_j)[None, :] * stride_kt
            + kvh * stride_kht
            + offs_d[:, None],
            mask=mask_j[None, :],
            other=0.0,
        )
        qk = tl.dot(q, ke.to(q.dtype)) * sm_scale  # [R, L_PAD]
        vis = mask_r[:, None] & mask_j[None, :] & (offs_j[None, :] <= row_l[:, None])
        qk = tl.where(vis, qk, float("-inf"))
        ve = tl.load(
            V_Ext
            + (q_start + offs_j)[:, None] * stride_vt
            + kvh * stride_vht
            + offs_dv[None, :],
            mask=mask_j[:, None],
            other=0.0,
        )
        m_i = tl.max(qk, 1)
        m_safe = tl.where(m_i == float("-inf"), 0.0, m_i)
        p = tl.exp(qk - m_safe[:, None])
        l_i = tl.sum(p, 1)
        acc = tl.dot(p.to(ve.dtype), ve)
    elif n_hi > n_lo:
        q = tl.load(
            Q
            + (q_start + row_l)[:, None] * stride_qt
            + row_h[:, None] * stride_qh
            + offs_d[None, :],
            mask=mask_r[:, None],
            other=0.0,
        )
        q = q.to(K_Buffer.dtype.element_ty)
        for start_n in tl.range(n_lo, n_hi, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < n_hi
            loc = tl.load(kv_indices + kv_start + offs_n, mask=mask_n, other=0)
            k = tl.load(
                K_Buffer
                + loc[None, :] * stride_kbs
                + kvh * stride_kh
                + offs_d[:, None],
                mask=mask_n[None, :],
                other=0.0,
            )
            qk = tl.dot(q, k) * sm_scale  # [R, BLOCK_N]
            vis = mask_n[None, :] & mask_r[:, None]
            if SLIDING_WINDOW > 0:
                vis = vis & ((P + row_l)[:, None] <= offs_n[None, :] + SLIDING_WINDOW)
            qk = tl.where(vis, qk, float("-inf"))
            v = tl.load(
                V_Buffer
                + loc[:, None] * stride_vbs
                + kvh * stride_vh
                + offs_dv[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            m_new = tl.maximum(m_i, tl.max(qk, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp(m_i - m_safe)
            p = tl.exp(qk - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

    has = l_i > 0.0
    out = acc / tl.where(has, l_i, 1.0)[:, None]
    lse = tl.where(has, m_i + tl.log(tl.where(has, l_i, 1.0)), float("-inf"))
    tl.store(
        Att_Out
        + b * stride_ob
        + row_h[:, None] * stride_oh
        + s * stride_os
        + row_l[:, None] * stride_ol
        + offs_dv[None, :],
        out,
        mask=mask_r[:, None],
    )
    tl.store(
        Att_Lse + b * stride_lb + row_h * stride_lh + s * stride_ls + row_l,
        lse,
        mask=mask_r,
    )


@triton.jit
def _draft_swa_stage2(
    Att_Out,
    Att_Lse,
    O,
    qo_indptr,
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    stride_ot,
    stride_oh_out,
    L_PAD: tl.constexpr,
    NS: tl.constexpr,  # N_SPLITS + 1 (last = block-block part)
    NS_PAD: tl.constexpr,
    DV: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    offs_l = tl.arange(0, L_PAD)
    offs_s = tl.arange(0, NS_PAD)
    offs_dv = tl.arange(0, DV)
    q_start = tl.load(qo_indptr + b)
    l_ext = tl.load(qo_indptr + b + 1) - q_start
    mask_l = offs_l < l_ext
    lse = tl.load(
        Att_Lse
        + b * stride_lb
        + h * stride_lh
        + offs_s[:, None] * stride_ls
        + offs_l[None, :],
        mask=(offs_s[:, None] < NS) & mask_l[None, :],
        other=float("-inf"),
    )
    m = tl.max(lse, 0)
    m_safe = tl.where(m == float("-inf"), 0.0, m)
    den = tl.sum(tl.exp(lse - m_safe[None, :]), 0)
    o = tl.zeros([L_PAD, DV], dtype=tl.float32)
    base_lse = Att_Lse + b * stride_lb + h * stride_lh + offs_l
    base_ao = (
        Att_Out
        + b * stride_ob
        + h * stride_oh
        + offs_l[:, None] * stride_ol
        + offs_dv[None, :]
    )
    for si in range(NS):
        lse_s = tl.load(base_lse + si * stride_ls, mask=mask_l, other=float("-inf"))
        w_s = tl.exp(lse_s - m_safe)
        ao_s = tl.load(
            base_ao + si * stride_os,
            mask=mask_l[:, None] & (lse_s > float("-inf"))[:, None],
            other=0.0,
        )
        o += ao_s * w_s[:, None]
    o = o / tl.where(den > 0, den, 1.0)[:, None]
    tl.store(
        O
        + (q_start + offs_l)[:, None] * stride_ot
        + h * stride_oh_out
        + offs_dv[None, :],
        o.to(O.dtype.element_ty),
        mask=mask_l[:, None],
    )


# Rows of the GQA-packed tile (G q heads x L_PAD block tokens): tl.arange needs
# a power of two and tl.dot at least 16; 128 bounds the per-program tile.
_MIN_ROWS, _MAX_ROWS = 16, 128


def can_handle(
    q,
    k,
    v,
    k_buffer,
    v_buffer,
    qo_indptr,
    max_len_extend,
    *,
    causal,
    sinks,
    logit_cap,
    xai_temperature_len,
    score_mod,
) -> bool:
    if not causal or sinks is not None or score_mod is not None:
        return False
    if logit_cap and logit_cap > 0:
        return False
    if xai_temperature_len is not None and xai_temperature_len > 0:
        return False
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        return False
    hq, hkv, d, dv = q.shape[1], k.shape[1], q.shape[2], v.shape[2]
    if hkv == 0 or hq % hkv:
        return False
    if k.shape[2] != d or k_buffer.shape[2] != d or v_buffer.shape[2] != dv:
        return False
    if k_buffer.shape[1] != hkv or v_buffer.shape[1] != hkv:
        return False
    if d not in (64, 128, 256) or dv not in (64, 128, 256):
        return False
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        return False
    if k_buffer.stride(-1) != 1 or v_buffer.stride(-1) != 1:
        return False
    if k_buffer.dtype not in (torch.bfloat16, torch.float16):
        return False
    try:
        mle = int(max_len_extend)
    except (TypeError, ValueError):
        return False
    bs = qo_indptr.shape[0] - 1
    if bs < 1 or mle < 1 or mle > 16 or q.shape[0] != bs * mle:
        return False
    rows = hq // hkv * triton.next_power_of_2(mle)
    return _MIN_ROWS <= rows <= _MAX_ROWS and rows & (rows - 1) == 0


def draft_swa_verify_fwd(
    q,
    k,
    v,
    o,
    k_buffer,
    v_buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    max_len_extend,
    sm_scale,
    sliding_window_size,
    n_splits=None,
    block_n=64,
    num_warps=4,
):
    """q: [T, Hq, D]; k/v: [T, Hkv, D] (may be strided column slices);
    o: [T, Hq, Dv] output. kv_indptr/kv_indices describe the (window) prefix.
    """
    bs = qo_indptr.shape[0] - 1
    hq, hkv, d, dv = q.shape[1], k.shape[1], q.shape[2], v.shape[2]
    g = hq // hkv
    l_pad = triton.next_power_of_2(int(max_len_extend))
    if n_splits is None:
        n_splits = 16 if bs <= 8 else 8
    att_lse = torch.empty(
        (bs, hq, n_splits + 1, l_pad), dtype=torch.float32, device=q.device
    )
    att_out = att_lse.new_empty((*att_lse.shape, dv))
    sw = (
        int(sliding_window_size)
        if sliding_window_size and sliding_window_size > 0
        else 0
    )
    _draft_swa_stage1[(bs, hkv, n_splits + 1)](
        q,
        k,
        v,
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        att_out,
        att_lse,
        sm_scale,
        q.stride(0),
        q.stride(1),
        k_buffer.stride(0),
        k_buffer.stride(1),
        v_buffer.stride(0),
        v_buffer.stride(1),
        att_out.stride(0),
        att_out.stride(1),
        att_out.stride(2),
        att_out.stride(3),
        att_lse.stride(0),
        att_lse.stride(1),
        att_lse.stride(2),
        SLIDING_WINDOW=sw,
        G=g,
        L_PAD=l_pad,
        N_SPLITS=n_splits,
        D=d,
        DV=dv,
        BLOCK_N=block_n,
        LB=max(16, l_pad),
        num_warps=num_warps,
        num_stages=1,
        **_AMD_KW,
    )
    _draft_swa_stage2[(bs, hq)](
        att_out,
        att_lse,
        o,
        qo_indptr,
        att_out.stride(0),
        att_out.stride(1),
        att_out.stride(2),
        att_out.stride(3),
        att_lse.stride(0),
        att_lse.stride(1),
        att_lse.stride(2),
        o.stride(0),
        o.stride(1),
        L_PAD=l_pad,
        NS=n_splits + 1,
        NS_PAD=triton.next_power_of_2(n_splits + 1),
        DV=dv,
        num_warps=2,
        num_stages=1,
    )
    return o


# ---------------------------------------------------------------------------
# Packed shared-KV kernel: the shapes the GQA kernel above cannot compile.
#
# The K3.1 DFlash2 draft is absorbed MLA: q [T, H, 576] bf16 (512 latent + 64
# rope), one shared KV head whose FP8 cache row is [latent 512 | rope 64], and
# V is the latent slice (Dv 512); H is 12 a TP8 rank, or 96 under DCP8, where a
# rank attends only the window keys it owns and returns (out, lse) partials.
# ``D`` is therefore not a power of two (two dots: D0 + D1), ``H`` neither (a
# masked BLOCK_H-head tile), and the cache is FP8 (widened to q's dtype, which
# is exact; the PR's kernel instead narrows q to the cache dtype).
#
# One tile is BLOCK_H heads x L_PAD block rows, so a KV tile is loaded once for
# all of its (row, head) pairs. The keys of a request are either a prefix rail
# (kv_indptr / kv_indices, plus the block's own K/V read in place), or the
# positions [pos - W, pos] a DCP rank owns, addressed straight from the draft
# KV ring or req_to_token with no index list.
# ---------------------------------------------------------------------------


@triton.jit
def _packed_tile_update(qk, vis, v, m_i, l_i, acc):
    """One online-softmax step over a key tile: qk [R, N] fp32 (scaled), v [N, Dv]."""
    qk = tl.where(vis, qk, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(qk, 1))
    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp(m_i - m_safe)
    p = tl.exp(qk - m_safe[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    # accumulate in place: a separate product tile would double acc's registers
    acc *= alpha[:, None]
    acc += tl.dot(p.to(v.dtype), v)
    return m_new, l_i, acc


@triton.jit
def _draft_swa_packed_stage1(
    Q,  # [T, H, D0 + D1] (strided)
    K_Ext,  # [T, 1, D] (strided) block keys; rail mode only
    V_Ext,  # [T, 1, DV]
    K_Buffer,  # [slots, 1, D] fp8 / bf16
    V_Buffer,  # [slots, 1, DV]
    qo_indptr,  # rail mode
    kv_indptr,
    kv_indices,
    positions,  # [T] position mode
    req_pool_indices,  # [BS]
    req_to_token,
    v2p,
    min_pos,
    Att_Out,  # [BS, H, NS, L_PAD, DV] fp32 partials (split mode)
    Att_Lse,  # [BS, H, NS, L_PAD] fp32
    O,  # [T, H, DV] (direct mode)
    O_Lse,  # [T, H] fp32 (direct mode, STORE_LSE)
    sm_scale,
    lse_scale,
    n_splits,  # window splits launched (a run-time value: one build serves all)
    stride_qt,
    stride_qh,
    stride_ket,
    stride_vet,
    stride_kbs,
    stride_vbs,
    stride_r2t,
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    stride_ot,
    stride_oh_out,
    stride_olt,
    H: tl.constexpr,
    L_EXT: tl.constexpr,  # rows a request (position mode)
    L_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    D0: tl.constexpr,
    D1: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    LB: tl.constexpr,
    WINDOW: tl.constexpr,
    POS_MODE: tl.constexpr,
    DIRECT: tl.constexpr,  # n_splits == 1: write the final rows, no stage 2
    STORE_LSE: tl.constexpr,
    DCP_SIZE: tl.constexpr,
    DCP_RANK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    RING_ROWS: tl.constexpr,
    HAS_V2P: tl.constexpr,
    HAS_MIN_POS: tl.constexpr,
):
    b = tl.program_id(0)
    ht = tl.program_id(1)
    s = tl.program_id(2)
    R: tl.constexpr = BLOCK_H * L_PAD

    offs_r = tl.arange(0, R)
    row_l = offs_r % L_PAD
    row_h = ht * BLOCK_H + offs_r // L_PAD
    offs_d0 = tl.arange(0, D0)
    offs_dv = tl.arange(0, DV)
    dot_dtype = Q.dtype.element_ty

    if POS_MODE:
        q_start = b * L_EXT
        l_ext = L_EXT
        mask_l = row_l < L_EXT
        rpi = tl.load(req_pool_indices + b).to(tl.int64)
        pos_r = tl.load(positions + q_start + row_l, mask=mask_l, other=0).to(tl.int32)
        pos_hi = tl.max(tl.where(mask_l, pos_r, -1), 0)
        pos_lo = tl.min(tl.where(mask_l, pos_r, 2147483647), 0)
        floor = 0
        if HAS_MIN_POS:
            floor = tl.load(min_pos + rpi).to(tl.int32)
        # Union of the rows' windows; row_lo / pos_r below cut each row's own.
        lo = tl.maximum(tl.maximum(pos_lo - WINDOW, 0), floor)
        first = lo + (DCP_RANK + DCP_SIZE - lo % DCP_SIZE) % DCP_SIZE
        nk = tl.where(pos_hi >= first, (pos_hi - first) // DCP_SIZE + 1, 0)
        row_lo = tl.maximum(pos_r - WINDOW, floor)
        kv_start = 0
        n_start = 0
        P = 0
    else:
        q_start = tl.load(qo_indptr + b)
        l_ext = tl.load(qo_indptr + b + 1) - q_start
        kv_start = tl.load(kv_indptr + b)
        P = tl.load(kv_indptr + b + 1) - kv_start
        n_start = 0
        if WINDOW > 0:
            # Keys below P - W are invisible to every row (row 0 sees n >= P - W).
            n_start = tl.maximum(P - WINDOW, 0)
        nk = P - n_start
    mask_r = (row_l < l_ext) & (row_h < H)

    per_split = tl.cdiv(tl.cdiv(nk, n_splits), BLOCK_N) * BLOCK_N
    j_lo = per_split * s
    j_hi = tl.minimum(j_lo + per_split, nk)
    # Rail mode attends the block's own keys in the direct program, or in the
    # extra split (s == n_splits) of a split launch.
    work = j_hi > j_lo
    if not POS_MODE:
        run_block = s == n_splits
        if DIRECT:
            run_block = s == 0
        work = work | run_block

    m_i = tl.zeros([R], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([R], dtype=tl.float32)
    acc = tl.zeros([R, DV], dtype=tl.float32)

    if work:
        q_off = (q_start + row_l) * stride_qt + row_h * stride_qh
        q0 = tl.load(
            Q + q_off[:, None] + offs_d0[None, :], mask=mask_r[:, None], other=0.0
        )
        if D1 > 0:
            offs_d1 = D0 + tl.arange(0, D1)
            q1 = tl.load(
                Q + q_off[:, None] + offs_d1[None, :], mask=mask_r[:, None], other=0.0
            )
        for j0 in tl.range(j_lo, j_hi, BLOCK_N):
            offs_j = j0 + tl.arange(0, BLOCK_N)
            mask_n = offs_j < j_hi
            if POS_MODE:
                key_pos = first + offs_j * DCP_SIZE
                if RING_ROWS > 0:
                    loc = 1 + rpi * RING_ROWS + (key_pos // DCP_SIZE) % RING_ROWS
                else:
                    tok = tl.load(
                        req_to_token + rpi * stride_r2t + key_pos, mask=mask_n, other=0
                    ).to(tl.int64)
                    local_slot = tok // DCP_SIZE
                    page = local_slot // PAGE_SIZE
                    if HAS_V2P:
                        page = tl.where(tok < 0, 0, page)
                        page = tl.maximum(
                            tl.load(v2p + page, mask=mask_n, other=0), 0
                        ).to(tl.int64)
                    loc = page * PAGE_SIZE + local_slot % PAGE_SIZE
                vis = (
                    mask_n[None, :]
                    & mask_r[:, None]
                    & (key_pos[None, :] >= row_lo[:, None])
                    & (key_pos[None, :] <= pos_r[:, None])
                )
            else:
                offs_n = n_start + offs_j
                loc = tl.load(kv_indices + kv_start + offs_n, mask=mask_n, other=0).to(
                    tl.int64
                )
                vis = mask_n[None, :] & mask_r[:, None]
                if WINDOW > 0:
                    vis = vis & ((P + row_l)[:, None] <= offs_n[None, :] + WINDOW)
            k_row = K_Buffer + loc[None, :] * stride_kbs
            k0 = tl.load(k_row + offs_d0[:, None], mask=mask_n[None, :], other=0.0).to(
                dot_dtype
            )
            qk = tl.dot(q0, k0)
            if D1 > 0:
                k1 = tl.load(
                    k_row + offs_d1[:, None], mask=mask_n[None, :], other=0.0
                ).to(dot_dtype)
                qk += tl.dot(q1, k1)
            vt = tl.load(
                V_Buffer + loc[:, None] * stride_vbs + offs_dv[None, :],
                mask=mask_n[:, None],
                other=0.0,
            ).to(dot_dtype)
            m_i, l_i, acc = _packed_tile_update(qk * sm_scale, vis, vt, m_i, l_i, acc)
        if not POS_MODE:
            if run_block:
                offs_b = tl.arange(0, LB)
                mask_b = offs_b < l_ext
                ke_row = K_Ext + (q_start + offs_b)[None, :] * stride_ket
                ke0 = tl.load(
                    ke_row + offs_d0[:, None], mask=mask_b[None, :], other=0.0
                ).to(dot_dtype)
                qk = tl.dot(q0, ke0)
                if D1 > 0:
                    ke1 = tl.load(
                        ke_row + offs_d1[:, None], mask=mask_b[None, :], other=0.0
                    ).to(dot_dtype)
                    qk += tl.dot(q1, ke1)
                vis = (
                    mask_r[:, None]
                    & mask_b[None, :]
                    & (offs_b[None, :] <= row_l[:, None])
                )
                ve = tl.load(
                    V_Ext + (q_start + offs_b)[:, None] * stride_vet + offs_dv[None, :],
                    mask=mask_b[:, None],
                    other=0.0,
                ).to(dot_dtype)
                m_i, l_i, acc = _packed_tile_update(
                    qk * sm_scale, vis, ve, m_i, l_i, acc
                )

    has = l_i > 0.0
    out = acc / tl.where(has, l_i, 1.0)[:, None]
    lse = tl.where(has, m_i + tl.log(tl.where(has, l_i, 1.0)), float("-inf"))
    if DIRECT:
        tl.store(
            O
            + (q_start + row_l)[:, None] * stride_ot
            + row_h[:, None] * stride_oh_out
            + offs_dv[None, :],
            out.to(O.dtype.element_ty),
            mask=mask_r[:, None],
        )
        if STORE_LSE:
            tl.store(
                O_Lse + (q_start + row_l) * stride_olt + row_h,
                lse * lse_scale,
                mask=mask_r,
            )
    else:
        tl.store(
            Att_Lse + b * stride_lb + row_h * stride_lh + s * stride_ls + row_l,
            lse,
            mask=mask_r,
        )
        # An idle split leaves its partial rows unwritten: stage 2 skips -inf.
        if work:
            tl.store(
                Att_Out
                + b * stride_ob
                + row_h[:, None] * stride_oh
                + s * stride_os
                + row_l[:, None] * stride_ol
                + offs_dv[None, :],
                out,
                mask=mask_r[:, None],
            )


@triton.jit
def _draft_swa_packed_stage2(
    Att_Out,
    Att_Lse,
    O,
    O_Lse,
    lse_scale,
    ns,  # partials a row: a run-time value
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    stride_ot,
    stride_oh_out,
    stride_olt,
    L_EXT: tl.constexpr,  # rows a request (every request has the same)
    SPLIT_BLOCK: tl.constexpr,
    DV: tl.constexpr,
    STORE_LSE: tl.constexpr,
):
    """Log-sum-exp merge of the ns partials of one (request, head, row).

    A step reads SPLIT_BLOCK partials as one tile, so the 33 of a batch-1
    launch merge in three steps instead of 33 dependent round trips."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    row_l = tl.program_id(2)
    offs_s = tl.arange(0, SPLIT_BLOCK)
    offs_dv = tl.arange(0, DV)
    lse_base = Att_Lse + b * stride_lb + h * stride_lh + row_l
    ao_base = Att_Out + b * stride_ob + h * stride_oh + row_l * stride_ol
    m = tl.zeros([1], dtype=tl.float32) - float("inf")
    den = tl.zeros([1], dtype=tl.float32)
    o = tl.zeros([DV], dtype=tl.float32)
    for s0 in tl.range(0, ns, SPLIT_BLOCK):
        split = s0 + offs_s
        lse = tl.load(
            lse_base + split * stride_ls, mask=split < ns, other=float("-inf")
        )
        m_new = tl.maximum(m, tl.max(lse, 0))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m - m_safe)
        w = tl.exp(lse - m_safe)
        # an idle split left its rows unwritten (lse -inf)
        ao = tl.load(
            ao_base + split[:, None] * stride_os + offs_dv[None, :],
            mask=(lse > float("-inf"))[:, None],
            other=0.0,
        )
        o = o * alpha + tl.sum(ao * w[:, None], 0)
        den = den * alpha + tl.sum(w, 0)
        m = m_new
    has = den > 0.0
    o = o / tl.where(has, den, 1.0)
    row = b * L_EXT + row_l
    tl.store(
        O + row * stride_ot + h * stride_oh_out + offs_dv, o.to(O.dtype.element_ty)
    )
    if STORE_LSE:
        total = tl.where(has, m + tl.log(tl.where(has, den, 1.0)), float("-inf"))
        tl.store(O_Lse + row * stride_olt + h, tl.sum(total, 0) * lse_scale)


# Tile bounds. Compiled for gfx950 (D 576, Dv 512, 4 warps), stage 1 keeps the
# q, K/V and acc tiles in registers without a spill up to 64 rows when a wave may
# use all 512 VGPRs (waves_per_eu 1); at waves_per_eu 2 even 16 rows spill 85.
_PACKED_MAX_ROWS = 64
_PACKED_MAX_TILE_ELEMS = _PACKED_MAX_ROWS * 576
_PACKED_BLOCK_N = 64
_PACKED_NUM_WARPS = 4
_PACKED_AMD_KW = dict(_AMD_KW, waves_per_eu=1) if _AMD_KW else _AMD_KW
# Stage-1 programs a launch aims for (verify_mla.TARGET_PROGRAMS).
_PACKED_TARGET_PROGRAMS = 512
_PACKED_MAX_SPLITS = 32
# partials stage 2 merges a step
_PACKED_SPLIT_BLOCK = 16
# A window of at most this many key tiles runs as one direct launch: a second
# (merge) launch costs more than walking a few tiles in one program.
_PACKED_DIRECT_KEY_TILES = 8
_PACKED_KV_DTYPES = (torch.bfloat16, torch.float16, torch.float8_e4m3fn)
_LOG2E = 1.4426950408889634


def _split_dim(d: int) -> Optional[Tuple[int, int]]:
    """(D0, D1): d as one power of two, or two (each >= 16, for tl.dot)."""
    if d < 16:
        return None
    d0 = 1 << (d.bit_length() - 1)
    d1 = d - d0
    if d1 and (d1 < 16 or d1 & (d1 - 1)):
        return None
    return d0, d1


def packed_tile_heads(h: int, l_pad: int, d: int, dv: int) -> List[int]:
    """Every head count a tile may take, ascending: BLOCK_H x L_PAD rows within
    [16 (tl.dot), 64] and the compiled tile size. Heads past H are masked, so a
    tile may be wider than H to reach 16 rows."""
    heads = []
    block_h = 1
    while block_h <= max(triton.next_power_of_2(h), _MIN_ROWS // l_pad):
        rows = block_h * l_pad
        if (
            _MIN_ROWS <= rows <= _PACKED_MAX_ROWS
            and rows * max(d, dv) <= _PACKED_MAX_TILE_ELEMS
        ):
            heads.append(block_h)
        block_h *= 2
    return heads


def packed_num_splits(bs: int, head_tiles: int, max_keys: Optional[int]) -> int:
    """Window splits of a launch (1 = direct, no merge launch).

    Every split walks whole BLOCK_N key tiles. A short window (a DCP rank's
    share, or a small one) stays one program; a long one is cut until either a
    split is one key tile or the launch reaches the program budget, so batch 1
    fills the device and a large batch is not over-split.
    """
    budget = max(1, _PACKED_TARGET_PROGRAMS // max(1, bs * head_tiles))
    want = min(budget, _PACKED_MAX_SPLITS)
    if max_keys is None:
        return want
    key_tiles = max(1, -(-max_keys // _PACKED_BLOCK_N))
    if key_tiles <= _PACKED_DIRECT_KEY_TILES:
        return 1
    tiles_per_split = -(-key_tiles // min(want, key_tiles))
    return -(-key_tiles // tiles_per_split)


def packed_plan(
    bs: int, h: int, l_pad: int, d: int, dv: int, max_keys: Optional[int]
) -> Tuple[int, int]:
    """(heads a tile, window splits) of a launch.

    Widening the cached K/V tile dominates a program's loop whatever the rows
    that share it, so a wide tile does the most work per instruction but takes
    longer per key tile. A small batch therefore takes the narrowest tile that
    still gives every (head tile, key tile) its own program within the budget;
    past that, the widest."""
    tiles = packed_tile_heads(h, l_pad, d, dv)
    if max_keys is None:
        per_tile = _PACKED_MAX_SPLITS
    else:
        key_tiles = max(1, -(-max_keys // _PACKED_BLOCK_N))
        per_tile = (
            1
            if key_tiles <= _PACKED_DIRECT_KEY_TILES
            else min(key_tiles, _PACKED_MAX_SPLITS)
        )
    block_h = tiles[-1]
    for heads in tiles:
        if bs * -(-h // heads) * per_tile <= _PACKED_TARGET_PROGRAMS:
            block_h = heads
            break
    return block_h, packed_num_splits(bs, -(-h // block_h), max_keys)


def _packed_shape_reason(q, k_buffer, v_buffer, rows_per_req, tile_heads):
    if q.dim() != 3 or k_buffer.dim() != 3 or v_buffer.dim() != 3:
        return "q / KV buffers are not [n, heads, dim]"
    if q.dtype not in (torch.bfloat16, torch.float16):
        return f"q dtype {q.dtype}"
    if k_buffer.dtype not in _PACKED_KV_DTYPES or v_buffer.dtype != k_buffer.dtype:
        return f"KV cache dtype {k_buffer.dtype} / {v_buffer.dtype}"
    if k_buffer.dtype != torch.float8_e4m3fn and k_buffer.dtype != q.dtype:
        return f"KV cache dtype {k_buffer.dtype} differs from q's {q.dtype}"
    if k_buffer.shape[1] != 1 or v_buffer.shape[1] != 1:
        return f"{k_buffer.shape[1]} KV heads (one shared KV head only)"
    h, d, dv = q.shape[1], q.shape[2], v_buffer.shape[2]
    if k_buffer.shape[2] != d:
        return f"key dim {k_buffer.shape[2]} != q dim {d}"
    if _split_dim(d) is None:
        return f"qk dim {d} is not one or two powers of two"
    if dv < 16 or dv > 512 or dv & (dv - 1):
        return f"v dim {dv}"
    if q.stride(-1) != 1 or k_buffer.stride(-1) != 1 or v_buffer.stride(-1) != 1:
        return "strided head dim"
    if not 1 <= rows_per_req <= 16:
        return f"{rows_per_req} rows a request"
    l_pad = triton.next_power_of_2(rows_per_req)
    tiles = packed_tile_heads(h, l_pad, d, dv)
    if not tiles:
        return f"no tile fits {h} heads x {rows_per_req} rows at dim {d}"
    if tile_heads and tile_heads not in tiles:
        return f"tile of {tile_heads} heads x {l_pad} rows (one of {tiles} heads)"
    return None


def packed_unsupported_reason(
    q,
    k,
    v,
    k_buffer,
    v_buffer,
    qo_indptr,
    max_len_extend,
    *,
    causal,
    sinks,
    logit_cap,
    xai_temperature_len,
    score_mod,
    sliding_window_size,
    tile_heads=None,
) -> Optional[str]:
    """Why the packed rail kernel cannot serve this verify block, or None."""
    if not causal:
        return "non-causal block"
    if sinks is not None or score_mod is not None:
        return "sinks / score_mod"
    if logit_cap and logit_cap > 0:
        return "logit cap"
    if xai_temperature_len is not None and xai_temperature_len > 0:
        return "xai temperature"
    try:
        mle = int(max_len_extend)
    except (TypeError, ValueError):
        return "max_len_extend is not an int"
    if k.dim() != 3 or v.dim() != 3:
        return "block k / v are not [n, heads, dim]"
    reason = _packed_shape_reason(q, k_buffer, v_buffer, mle, tile_heads)
    if reason is not None:
        return reason
    if k.shape[1] != 1 or v.shape[1] != 1:
        return f"{k.shape[1]} block KV heads"
    if k.shape[2] != q.shape[2] or v.shape[2] != v_buffer.shape[2]:
        return "block k / v dims differ from the cache's"
    if k.dtype != q.dtype or v.dtype != q.dtype:
        return f"block k / v dtype {k.dtype} / {v.dtype}"
    if k.stride(-1) != 1 or v.stride(-1) != 1:
        return "strided head dim"
    bs = qo_indptr.shape[0] - 1
    if bs < 1 or q.shape[0] != bs * mle or k.shape[0] != q.shape[0]:
        return "ragged block lengths"
    # the window trims the prefix only; block-block pairs must all be inside it
    if sliding_window_size and 0 < sliding_window_size < mle:
        return f"window {sliding_window_size} shorter than the block"
    return None


def _packed_launch(
    *,
    q,
    k,
    v,
    k_buffer,
    v_buffer,
    o,
    o_lse,
    bs,
    rows_per_req,
    window,
    max_keys,
    sm_scale,
    lse_scale,
    pos_mode,
    qo_indptr=None,
    kv_indptr=None,
    kv_indices=None,
    positions=None,
    req_pool_indices=None,
    req_to_token=None,
    v2p=None,
    min_pos=None,
    dcp_size=1,
    dcp_rank=0,
    page_size=1,
    ring_rows=0,
    n_splits=None,
    tile_heads=None,
):
    h, d, dv = q.shape[1], q.shape[2], v_buffer.shape[2]
    d0, d1 = _split_dim(d)
    l_pad = triton.next_power_of_2(rows_per_req)
    block_h, auto_splits = packed_plan(bs, h, l_pad, d, dv, max_keys)
    if tile_heads:
        block_h = tile_heads
        auto_splits = packed_num_splits(bs, -(-h // block_h), max_keys)
    head_tiles = -(-h // block_h)
    # an override stays within 31-bit partial offsets
    n_splits = max(1, min(n_splits or auto_splits, 4 * _PACKED_MAX_SPLITS))
    while n_splits > 1 and bs * h * (n_splits + 1) * l_pad * dv >= 2**31:
        n_splits //= 2
    direct = n_splits == 1
    store_lse = o_lse is not None
    if direct:
        att_out = att_lse = None
        ao_strides, al_strides = (0, 0, 0, 0), (0, 0, 0)
        grid = (bs, head_tiles, 1)
    else:
        ns = n_splits + (0 if pos_mode else 1)
        att_lse = torch.empty((bs, h, ns, l_pad), dtype=torch.float32, device=q.device)
        att_out = att_lse.new_empty((*att_lse.shape, dv))
        ao_strides = tuple(att_out.stride(i) for i in range(4))
        al_strides = tuple(att_lse.stride(i) for i in range(3))
        grid = (bs, head_tiles, ns)
    o_lse_stride = o_lse.stride(0) if store_lse else 0
    _draft_swa_packed_stage1[grid](
        q,
        k,
        v,
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        positions,
        req_pool_indices,
        req_to_token,
        v2p,
        min_pos,
        att_out,
        att_lse,
        o if direct else None,
        o_lse if direct else None,
        sm_scale,
        lse_scale,
        n_splits,
        q.stride(0),
        q.stride(1),
        k.stride(0) if k is not None else 0,
        v.stride(0) if v is not None else 0,
        k_buffer.stride(0),
        v_buffer.stride(0),
        req_to_token.stride(0) if req_to_token is not None else 0,
        *ao_strides,
        *al_strides,
        o.stride(0),
        o.stride(1),
        o_lse_stride,
        H=h,
        L_EXT=rows_per_req,
        L_PAD=l_pad,
        BLOCK_H=block_h,
        D0=d0,
        D1=d1,
        DV=dv,
        BLOCK_N=_PACKED_BLOCK_N,
        LB=max(16, l_pad),
        WINDOW=window,
        POS_MODE=pos_mode,
        DIRECT=direct,
        STORE_LSE=store_lse,
        DCP_SIZE=dcp_size,
        DCP_RANK=dcp_rank,
        PAGE_SIZE=page_size,
        RING_ROWS=ring_rows,
        HAS_V2P=v2p is not None,
        HAS_MIN_POS=min_pos is not None,
        num_warps=_PACKED_NUM_WARPS,
        num_stages=1,
        **_PACKED_AMD_KW,
    )
    if direct:
        return
    _draft_swa_packed_stage2[(bs, h, rows_per_req)](
        att_out,
        att_lse,
        o,
        o_lse,
        lse_scale,
        ns,
        *ao_strides,
        *al_strides,
        o.stride(0),
        o.stride(1),
        o_lse_stride,
        L_EXT=rows_per_req,
        SPLIT_BLOCK=_PACKED_SPLIT_BLOCK,
        DV=dv,
        STORE_LSE=store_lse,
        num_warps=2,
        num_stages=1,
    )


def draft_swa_packed_fwd(
    q,
    k,
    v,
    o,
    k_buffer,
    v_buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    max_len_extend,
    sm_scale,
    sliding_window_size,
    n_splits=None,
    tile_heads=None,
):
    """``draft_swa_verify_fwd`` for one shared KV head of any head count, a
    two-part qk dim (576 = 512 + 64) and an FP8 or BF16 cache; q: [T, H, D],
    k: [T, 1, D], v: [T, 1, Dv] (strided), every request ``max_len_extend`` rows.
    ``packed_unsupported_reason`` must have returned None.
    """
    window = (
        int(sliding_window_size)
        if sliding_window_size and sliding_window_size > 0
        else 0
    )
    _packed_launch(
        q=q,
        k=k,
        v=v,
        k_buffer=k_buffer,
        v_buffer=v_buffer,
        o=o,
        o_lse=None,
        bs=qo_indptr.shape[0] - 1,
        rows_per_req=int(max_len_extend),
        window=window,
        max_keys=window or None,
        sm_scale=sm_scale,
        lse_scale=1.0,
        pos_mode=False,
        qo_indptr=qo_indptr,
        kv_indptr=kv_indptr,
        kv_indices=kv_indices,
        n_splits=n_splits,
        tile_heads=tile_heads,
    )
    return o


def window_partial_unsupported_reason(
    q, k_buffer, v_buffer, rows_per_req, window, *, dcp_size, tile_heads=None
) -> Optional[str]:
    """Why ``draft_swa_window_partial_fwd`` cannot serve this DCP window, or None."""
    if window is None or window <= 0:
        return "no sliding window"
    if rows_per_req < 1 or q.dim() != 3 or q.shape[0] % rows_per_req:
        return "ragged block lengths"
    if dcp_size < 1:
        return f"dcp size {dcp_size}"
    return _packed_shape_reason(q, k_buffer, v_buffer, rows_per_req, tile_heads)


def draft_swa_window_partial_fwd(
    q,
    k_buffer,
    v_buffer,
    positions,
    req_pool_indices,
    *,
    rows_per_req,
    window,
    sm_scale,
    dcp_size,
    dcp_rank,
    req_to_token=None,
    page_size=1,
    v2p=None,
    ring_rows_per_req=0,
    min_pos=None,
    lse_base2=True,
    n_splits=None,
    tile_heads=None,
):
    """Rank-local sliding-window partials of a DCP verify block.

    Row ``r`` (request ``r // rows_per_req``, position ``p``) attends the keys
    at positions ``[max(p - window, min_pos), p]`` this rank owns
    (``pos % dcp_size == dcp_rank``), read from the draft KV ring
    (``ring_rows_per_req``) or through ``req_to_token`` (and ``v2p``): the key
    set of ``mla_window_sparse_indices``, addressed without an index list. The
    block's own keys are read back from the cache.

    Returns (out [T, H, Dv] in q's dtype, lse [T, H] fp32, base 2 unless
    ``lse_base2`` is False; -inf and a zero row where the rank owns no key).
    """
    assert not (ring_rows_per_req and v2p is not None), "a ring has no page table"
    t, h = q.shape[0], q.shape[1]
    dv = v_buffer.shape[2]
    out = torch.empty((t, h, dv), dtype=q.dtype, device=q.device)
    lse = torch.empty((t, h), dtype=torch.float32, device=q.device)
    _packed_launch(
        q=q,
        k=None,
        v=None,
        k_buffer=k_buffer,
        v_buffer=v_buffer,
        o=out,
        o_lse=lse,
        bs=t // rows_per_req,
        rows_per_req=rows_per_req,
        window=int(window),
        # the union of a block's windows on one rank
        max_keys=-(-(int(window) + rows_per_req) // dcp_size),
        sm_scale=sm_scale,
        lse_scale=_LOG2E if lse_base2 else 1.0,
        pos_mode=True,
        positions=positions,
        req_pool_indices=req_pool_indices,
        req_to_token=req_to_token,
        v2p=v2p,
        min_pos=min_pos,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
        page_size=page_size,
        ring_rows=ring_rows_per_req,
        n_splits=n_splits,
        tile_heads=tile_heads,
    )
    return out, lse
