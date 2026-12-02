"""Kimi-K3 routed experts on gfx950: MXFP8 activations x MXFP4 weights (A8W4), the precision of
AITER's ``AITER_SITUV2_A8W4`` path, on AITER's preshuffled weights.

Pipeline: AITER moe_sorting -> AITER per-1x32 MXFP8 quant (natural scales, no scale sort) ->
gateup (SiTUv2 + MXFP8 requant fused) -> down (bf16 per sorted row) -> fp32 top-k reduce.
Kernels: ``python/sglang/kernels/jit/csrc/moe/k3_a8w4_gfx950.cuh``.
"""

from __future__ import annotations

import functools
import os
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Blocks of one expert per down work item, so a hot expert's blocks spread over workgroups.
_DOWN_SEG_BLOCKS = 8
# The down's y column chunk: 8 waves x 64 columns a workgroup (DownWsCfg::BN in the .cuh).
_Y_CHUNK_COLS = 512


@cache_once
def _module() -> Module:
    return load_jit(
        "k3_a8w4_moe_gfx950",
        cuda_files=["moe/k3_a8w4_gfx950.cuh"],
        cuda_wrappers=[
            ("gateup", "K3A8W4MoE::gateup"),
            ("down", "K3A8W4MoE::down"),
            ("reduce", "K3A8W4MoE::reduce"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def pick_block_m(num_tokens: int, top_k: int, num_experts: int) -> int:
    # MI350X block_m sweeps (uniform routing): 32 is best near 1K tokens (~18 rows an expert),
    # 64 from 2K (~37) up; 16 only at decode sizes, where neither beats AITER.
    rows_per_expert = num_tokens * top_k / num_experts
    if rows_per_expert <= 4:
        return 16
    if rows_per_expert <= 32:
        return 32
    return 64


def _sort_routes(
    topk_ids, topk_weights, *, num_experts: int, hidden: int, block_m: int
):
    """(sorted_ids, expert_ids, num_valid) in AITER's moe_sorting format, padded per block_m."""
    from aiter.fused_moe import moe_sorting

    sorted_ids, _, expert_ids, num_valid, _ = moe_sorting(
        topk_ids,
        topk_weights,
        num_experts,
        hidden,
        torch.bfloat16,
        block_size=block_m,
        accumulate=False,
    )
    return sorted_ids, expert_ids, num_valid


def quant_mxfp8(x: torch.Tensor):
    """[T, K] bf16 -> ([T, K] e4m3, [T, K/32] e8m0) as uint8, AITER's A8W4 activation quant."""
    from aiter import dtypes
    from aiter.ops.quant import per_1x32_mx_quant_hip

    q, s = per_1x32_mx_quant_hip(x, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0)
    return q.view(torch.uint8), s.view(torch.uint8)


def _gateup(
    a,
    a_scale,
    w13,
    w13_scale,
    sorted_ids,
    expert_ids,
    num_valid,
    *,
    block_m: int,
    beta: float,
    linear_beta: float,
):
    """-> (inter [rows, I] e4m3, inter_scale [rows, I/32] e8m0), rows in sorted order."""
    inter_dim = w13.shape[1] // 2
    rows = expert_ids.shape[0] * block_m
    inter = torch.empty(rows, inter_dim, dtype=torch.uint8, device=a.device)
    inter_scale = torch.empty(rows, inter_dim // 32, dtype=torch.uint8, device=a.device)
    _module().gateup(
        a,
        a_scale,
        w13.view(torch.uint8),
        w13_scale.view(torch.uint8),
        sorted_ids,
        expert_ids,
        num_valid,
        inter,
        inter_scale,
        block_m,
        float(beta),
        float(linear_beta),
    )
    return inter, inter_scale


# From this token count, AITER's FlyDSL stage-1 GEMM1 beats gateup_kernel on MI355X
# while emitting sorted FP8 activations + e8m0_shuffle scales that _down reads directly.
_AITER_STAGE1_MIN_TOKENS = 2048


def _aiter_situv2_a8w4_enabled() -> bool:
    # Match AITER's exact AITER_SITUV2_A8W4="1" toggle without importing srt.
    return os.environ.get("AITER_SITUV2_A8W4") == "1"


def _aiter_stage1_shuffled(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    beta: float,
    linear_beta: float,
    a_mx: Optional[tuple[torch.Tensor, torch.Tensor]],
):
    """Run AITER's tuned FlyDSL A8W4 stage-1 (sort + quant + GEMM1) and return
    (inter, inter_scale, sorted_ids, expert_ids, num_valid, block_m), or None
    when AITER's stage-1 is unavailable or does not emit the sorted FP8 +
    e8m0_shuffle layout consumed by _down(shuffled_scale=True)."""
    if not _aiter_situv2_a8w4_enabled() or torch.cuda.is_current_stream_capturing():
        return None
    inter_dim = w13.shape[1] // 2
    model_dim = w13.shape[2] * 2
    # AITER's tuned SiTUv2 A8W4 stage-1 requires square hidden==out (K==N),
    # K3.1's inter_dim=384, topk=16, and contiguous operands.
    if (
        inter_dim != 384
        or w2.shape[1] != model_dim
        or w2.shape[2] * 2 != inter_dim
        or topk_ids.shape[1] != 16
        or not (
            w13.is_contiguous()
            and w13_scale.is_contiguous()
            and w2.is_contiguous()
            and w2_scale.is_contiguous()
            and topk_ids.is_contiguous()
            and topk_weights.is_contiguous()
        )
    ):
        return None
    try:
        from aiter import ActivationType, QuantType, dtypes
        from aiter.fused_moe import (
            fused_moe_prepare_stage2,
            get_2stage_cfgs,
            get_padded_M,
        )
        from aiter.ops.flydsl.moe_common import GateMode
    except ImportError:
        return None

    w1_v = w13.view(dtypes.fp4x2)
    w2_v = w2.view(dtypes.fp4x2)
    w1_v.is_shuffled = True
    w2_v.is_shuffled = True
    w1_s = w13_scale.view(dtypes.fp8_e8m0)
    w2_s = w2_scale.view(dtypes.fp8_e8m0)
    if a_mx is not None:
        a_in = a_mx[0].view(dtypes.fp8)
        a_s = a_mx[1].view(dtypes.fp8_e8m0)
        if not (a_in.is_contiguous() and a_s.is_contiguous()):
            return None
        out_dtype = torch.bfloat16
    else:
        a_in = hidden_states
        a_s = None
        out_dtype = hidden_states.dtype

    # Verify AITER selects a 2-stage FlyDSL FP8-out stage-1 before invoking it,
    # so unsupported shapes or 1-stage/split-K configs fall back without raising.
    meta = get_2stage_cfgs(
        token=get_padded_M(topk_ids.shape[0]),
        model_dim=model_dim,
        inter_dim=inter_dim,
        expert=w13.shape[0],
        topk=topk_ids.shape[1],
        dtype=out_dtype,
        q_dtype_a=dtypes.fp8,
        q_dtype_w=dtypes.fp4x2,
        q_type=QuantType.per_1x32,
        use_g1u1=True,
        activation=ActivationType.Situv2,
        doweight_stage1=False,
        hidden_pad=0,
        intermediate_pad=0,
        is_shuffled=True,
        gate_mode=GateMode.INTERLEAVE,
        input_dtype=a_in.dtype,
    )
    if (
        meta.run_1stage
        or meta.full_impl is not None
        or meta.stage1 is None
        or meta.stage2 is None
        or meta.ksplit > 1
        or meta.block_m not in (32, 64)
    ):
        return None
    if not isinstance(meta.stage1, functools.partial):
        return None
    stage1_kw = meta.stage1.keywords
    kn1 = stage1_kw.get("kernelName1") or stage1_kw.get("kernelName") or ""
    if not (
        kn1.startswith("flydsl_moe1_afp8_")
        or (kn1.startswith("flydsl_mxmoe_g1_a8w4_") and "_native_scale_" not in kn1)
    ):
        return None

    s2 = fused_moe_prepare_stage2(
        a_in,
        w1_v,
        w2_v,
        topk_weights,
        topk_ids,
        activation=ActivationType.Situv2,
        quant_type=QuantType.per_1x32,
        doweight_stage1=False,
        w1_scale=w1_s,
        w2_scale=w2_s,
        a1_scale=a_s,
        dtype=out_dtype,
        beta=beta,
        linear_beta=linear_beta,
        gate_mode=GateMode.INTERLEAVE.value,
    )
    if (
        s2.a2_scale is None
        or s2.a2.dtype != dtypes.fp8
        or s2.a2_scale.dtype != dtypes.fp8_e8m0
    ):
        return None
    if len(s2._args) != 7:
        return None
    _, _, sorted_ids, expert_ids, num_valid, _, _ = s2._args
    rows = sorted_ids.shape[0]
    n_blocks = expert_ids.shape[0]
    if n_blocks == 0 or rows % n_blocks != 0:
        return None
    block_m = rows // n_blocks
    ig_pad = (inter_dim // 32 + 7) // 8 * 8
    inter = s2.a2.view(torch.uint8)
    inter_scale = s2.a2_scale.view(torch.uint8)
    if (
        block_m not in (32, 64)
        or inter.shape != (rows, inter_dim)
        or inter_scale.ndim != 2
        or inter_scale.shape[1] != ig_pad
        or inter_scale.shape[0] < ((rows + 31) // 32) * 32
    ):
        return None
    return inter, inter_scale, sorted_ids, expert_ids, num_valid, block_m


def _down(
    inter,
    inter_scale,
    w2,
    w2_scale,
    sorted_ids,
    expert_ids,
    num_valid,
    topk_weights,
    *,
    block_m: int,
    seg_blocks: int,
    shuffled_scale: bool = False,
):
    """-> (y, pos): y bf16 rows (unweighted) at their sorted row, laid out as
    [N / _Y_CHUNK_COLS][rows][_Y_CHUNK_COLS]; pos [T * top_k] int32 the sorted row of (token, slot)."""
    num_tokens, top_k = topk_weights.shape
    n, dev = w2.shape[1], inter.device
    y = torch.empty(sorted_ids.shape[0], n, dtype=torch.bfloat16, device=dev)
    pos = torch.empty(num_tokens * top_k, dtype=torch.int32, device=dev)
    # down_items_kernel's work list: a header and at most max_blocks / seg_blocks + E items, int4 each
    max_items = -(-expert_ids.shape[0] // seg_blocks) + w2.shape[0]
    work = torch.empty(4 * (1 + max_items), dtype=torch.int32, device=dev)
    _module().down(
        inter,
        inter_scale,
        w2.view(torch.uint8),
        w2_scale.view(torch.uint8),
        sorted_ids,
        expert_ids,
        num_valid,
        y,
        pos,
        topk_weights,
        work,
        block_m,
        seg_blocks,
        1 if shuffled_scale else 0,
    )
    return y, pos


def k3_a8w4_moe(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    beta: float,
    linear_beta: float,
    out: Optional[torch.Tensor] = None,
    a_mx: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Routed experts of one K3 MoE layer.

    hidden_states [T, K] bf16; topk_ids [T, topk] int32; topk_weights [T, topk] fp32;
    a_mx: hidden_states already through quant_mxfp8 (hidden_states then only gives the shape);
    w13 [E, 2I, K/2] / w13_scale [E * 2I, K/32] in AITER's gate/up-interleaved preshuffle
    (``shuffle_weight_a16w4(w, 16, True)`` / ``shuffle_scale_a16w4(s, E, True)``);
    w2 [E, N, I/2] / w2_scale [E * N, pad8(I/32)] likewise with ``gate_up=False``.
    out [T, N] bf16 may be a row-strided view.
    """
    num_tokens, hidden = hidden_states.shape
    num_experts = w13.shape[0]
    if out is None:
        out = torch.empty(
            num_tokens, w2.shape[1], dtype=torch.bfloat16, device=hidden_states.device
        )
    if num_tokens == 0:
        return out
    stage1 = (
        _aiter_stage1_shuffled(
            hidden_states,
            topk_ids,
            topk_weights,
            w13,
            w13_scale,
            w2,
            w2_scale,
            beta=beta,
            linear_beta=linear_beta,
            a_mx=a_mx,
        )
        if num_tokens >= _AITER_STAGE1_MIN_TOKENS and w13.shape[1] == 768
        else None
    )
    if stage1 is not None:
        inter, inter_scale, sorted_ids, expert_ids, num_valid, block_m = stage1
        shuffled_scale = True
    else:
        block_m = pick_block_m(num_tokens, topk_ids.shape[1], num_experts)
        sorted_ids, expert_ids, num_valid = _sort_routes(
            topk_ids,
            topk_weights,
            num_experts=num_experts,
            hidden=hidden,
            block_m=block_m,
        )
        a, a_scale = quant_mxfp8(hidden_states) if a_mx is None else a_mx
        inter, inter_scale = _gateup(
            a,
            a_scale,
            w13,
            w13_scale,
            sorted_ids,
            expert_ids,
            num_valid,
            block_m=block_m,
            beta=beta,
            linear_beta=linear_beta,
        )
        shuffled_scale = False
    y, pos = _down(
        inter,
        inter_scale,
        w2,
        w2_scale,
        sorted_ids,
        expert_ids,
        num_valid,
        topk_weights,
        block_m=block_m,
        seg_blocks=_DOWN_SEG_BLOCKS,
        shuffled_scale=shuffled_scale,
    )
    _module().reduce(y, topk_weights, pos, out, _Y_CHUNK_COLS)
    return out
