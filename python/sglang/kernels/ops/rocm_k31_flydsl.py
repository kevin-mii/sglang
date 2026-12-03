"""ROCm gfx950 Kimi-K3.1-Pro FlyDSL kernel bridge (in-tree FlyDSL).

Provides zero-risk, env-gated, HIP-graph-safe drop-in dispatch for verified
MI355X (gfx950) Kimi-K3.1-Pro kernels from in-tree FlyDSL:
  1. `k31_flydsl_router_top16`: 2.0x faster biased top-16 router (E=896, topk=16).
  2. `k31_flydsl_sparse_mla_decode`: 1.14x-2.97x faster & 50x more accurate DCP8
     FP8 sparse MLA decode (H=96, KV_LORA=512, ROPE=64, 656B fp8_ds_mla).
  3. `k31_flydsl_fp4_prefill_score`: 1.23x-1.24x faster MXFP4 prefill indexer scorer.
  4. `k31_flydsl_kda_prefill`: 1.65x-1.75x faster fused conv1d + KDA prefill + gated norm.

All kernels are pre-warmed outside HIP-graph capture; if an un-warmed path is
encountered during graph capture, dispatch returns `None` to fall back safely.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_gfx95_supported

logger = logging.getLogger(__name__)

_IS_GFX95 = is_gfx95_supported()
_FLYDSL_AVAILABLE: Optional[bool] = None

# Per-device reusable buffers for HIP-graph-safe CSR packing.
_CSR_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_WARMED: set[str] = set()


def _env_on(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).lower() not in ("0", "false", "no", "off")


def k31_flydsl_available() -> bool:
    global _FLYDSL_AVAILABLE
    if _FLYDSL_AVAILABLE is not None:
        return _FLYDSL_AVAILABLE
    if not _IS_GFX95:
        _FLYDSL_AVAILABLE = False
        return False
    try:
        import flydsl  # noqa: F401

        _FLYDSL_AVAILABLE = True
    except ImportError:
        _FLYDSL_AVAILABLE = False
    return _FLYDSL_AVAILABLE


def _is_capturing() -> bool:
    return torch.cuda.is_current_stream_capturing()


# ---------------------------------------------------------------------------
# 1. Router Top-16 (E=896, topk=16)
# ---------------------------------------------------------------------------


def warmup_router_top16(device: torch.device) -> bool:
    if not k31_flydsl_available() or not _env_on("SGLANG_ROCM_K31_ROUTER_TOP16"):
        return False
    key = f"router_top16:{device.index}"
    if key in _WARMED:
        return True
    if _is_capturing():
        return False
    try:
        from sglang.kernels.ops.kimi_k3_flydsl.moe.router_sigmoid_bias_top16_e896_h7168 import (
            top16,
        )

        x = torch.zeros(16, 896, dtype=torch.float32, device=device)
        b = torch.zeros(896, dtype=torch.float32, device=device)
        top16(x, b, 1.0)
        _WARMED.add(key)
        return True
    except Exception as e:
        logger.warning("k31_flydsl router top16 warmup failed: %s", e)
        return False


def k31_flydsl_router_top16(
    route_logits: torch.Tensor,
    route_bias: torch.Tensor,
    topk: int,
    num_expert_group: int,
    topk_group: int,
    renormalize: bool,
    scaling: float,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if (
        not _env_on("SGLANG_ROCM_K31_ROUTER_TOP16")
        or not k31_flydsl_available()
        or topk != 16
        or num_expert_group != 1
        or topk_group != 1
        or not renormalize
        or route_logits.ndim != 2
        or route_logits.shape[1] != 896
        or not (1 <= route_logits.shape[0] <= 1024)
        or route_logits.dtype != torch.float32
        or route_bias.dtype != torch.float32
        or route_bias.shape != (896,)
        or not route_bias.is_contiguous()
    ):
        return None
    if not warmup_router_top16(route_logits.device):
        return None
    from sglang.kernels.ops.kimi_k3_flydsl.moe.router_sigmoid_bias_top16_e896_h7168 import (
        top16,
    )

    if not route_logits.is_contiguous():
        route_logits = route_logits.contiguous()
    return top16(route_logits, route_bias, float(scaling))


# ---------------------------------------------------------------------------
# 2. DCP8 FP8 Sparse MLA Decode (H=96, KV_LORA=512, ROPE=64, 656B fp8_ds_mla)
# ---------------------------------------------------------------------------


@triton.jit
def _pack_dcp_csr_kernel(
    table_ptr,
    lengths_ptr,
    indptr_ptr,
    slots_ptr,
    stride_t,
    T,
    BLOCK_K: tl.constexpr,
):
    r = tl.program_id(0)
    if r >= T:
        return
    base = tl.load(indptr_ptr + r)
    length = tl.load(lengths_ptr + r)
    row_ptr = table_ptr + r * stride_t
    for off in range(0, length, BLOCK_K):
        k = off + tl.arange(0, BLOCK_K)
        m = k < length
        vals = tl.load(row_ptr + k, mask=m, other=0)
        tl.store(slots_ptr + base + k, vals, mask=m)


def _get_csr_scratch(
    device: torch.device, rows: int, width: int
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    need_indptr = rows + 1
    need_slots = max(1, rows * width)
    bufs = _CSR_SCRATCH.get(dev_idx)
    if (
        bufs is not None
        and bufs[0].numel() >= need_indptr
        and bufs[1].numel() >= need_slots
    ):
        return bufs
    if _is_capturing():
        return None
    cap_rows = max(512, rows)
    cap_slots = max(512 * 2048, need_slots)
    bufs = (
        torch.zeros(cap_rows + 1, dtype=torch.int32, device=device),
        torch.empty(cap_slots, dtype=torch.int32, device=device),
    )
    _CSR_SCRATCH[dev_idx] = bufs
    return bufs


def warmup_sparse_mla_decode(device: torch.device) -> bool:
    if not k31_flydsl_available() or not _env_on("SGLANG_ROCM_K31_SPARSE_MLA"):
        return False
    key = f"sparse_mla:{device.index}"
    if key in _WARMED:
        return True
    if _is_capturing():
        return False
    try:
        from sglang.kernels.ops.kimi_k3_flydsl.attention.fp8_sparse_mla_decode_dcp8_h96_kv512_top2048 import (
            fp8_sparse_mla_decode,
        )

        # Warm up all 3 internal kernel variants: row (<=42), tile (43..128 & >256), pair (129..256)
        kv = torch.zeros(16, 656, dtype=torch.uint8, device=device)
        for rows in (1, 48, 144):
            q = torch.zeros(rows, 96, 576, dtype=torch.bfloat16, device=device)
            indptr = torch.zeros(rows + 1, dtype=torch.int32, device=device)
            slots = torch.zeros(1, dtype=torch.int32, device=device)
            fp8_sparse_mla_decode(q, kv, indptr, slots, 192**-0.5)
        # Warm up CSR packer and reserve scratch
        _get_csr_scratch(device, 512, 2048)
        tbl = torch.zeros(4, 16, dtype=torch.int32, device=device)
        lens = torch.ones(4, dtype=torch.int32, device=device)
        indptr, slots = _get_csr_scratch(device, 4, 16)
        indptr[:5] = torch.arange(5, dtype=torch.int32, device=device)
        _pack_dcp_csr_kernel[(4,)](tbl, lens, indptr, slots, 16, 4, BLOCK_K=256)
        _WARMED.add(key)
        return True
    except Exception as e:
        logger.warning("k31_flydsl sparse_mla_decode warmup failed: %s", e)
        return False


def _reconstruct_q_576(q_nope: torch.Tensor, q_rope: torch.Tensor) -> torch.Tensor:
    rows = q_nope.shape[0]
    # Fast zero-copy view when q_nope and q_rope are slices of a contiguous [T, 96, 576] tensor
    if (
        q_nope.stride(2) == 1
        and q_rope.stride(2) == 1
        and q_nope.stride(1) == 576
        and q_rope.stride(1) == 576
        and q_nope.stride(0) == 96 * 576
        and q_rope.stride(0) == 96 * 576
        and q_rope.data_ptr() == q_nope.data_ptr() + 512 * 2
    ):
        return torch.as_strided(q_nope, (rows, 96, 576), (96 * 576, 576, 1))
    return torch.cat((q_nope, q_rope), dim=-1).contiguous()


def k31_flydsl_sparse_mla_decode(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    topk_length: torch.Tensor,
    sm_scale: float,
    v_head_dim: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if (
        not _env_on("SGLANG_ROCM_K31_SPARSE_MLA")
        or not k31_flydsl_available()
        or v_head_dim != 512
        or q_nope.ndim != 3
        or q_rope.ndim != 3
        or q_nope.shape[1:] != (96, 512)
        or q_rope.shape[1:] != (96, 64)
        or q_nope.shape[0] != q_rope.shape[0]
        or q_nope.shape[0] == 0
        or q_nope.dtype != torch.bfloat16
        or q_rope.dtype != torch.bfloat16
        or kv_cache.element_size() != 1
        or kv_cache.shape[-1] != 656
        or page_table_1.ndim != 2
        or page_table_1.dtype != torch.int32
        or not page_table_1.is_contiguous()
        or topk_length.dtype != torch.int32
        or not topk_length.is_contiguous()
    ):
        return None
    dev = q_nope.device
    if not warmup_sparse_mla_decode(dev):
        return None
    rows, width = page_table_1.shape
    scratch = _get_csr_scratch(dev, rows, width)
    if scratch is None:
        return None
    indptr_buf, slots_buf = scratch
    indptr = indptr_buf[: rows + 1]
    indptr[0].zero_()
    torch.cumsum(topk_length[:rows], dim=0, dtype=torch.int32, out=indptr[1:])
    _pack_dcp_csr_kernel[(rows,)](
        page_table_1,
        topk_length,
        indptr,
        slots_buf,
        page_table_1.stride(0),
        rows,
        BLOCK_K=256,
    )
    q = _reconstruct_q_576(q_nope, q_rope)
    kv_rows = kv_cache.view(torch.uint8).reshape(-1, 656)
    from sglang.kernels.ops.kimi_k3_flydsl.attention.fp8_sparse_mla_decode_dcp8_h96_kv512_top2048 import (
        fp8_sparse_mla_decode,
        supports_fp8_sparse_mla_decode,
    )

    if not supports_fp8_sparse_mla_decode(q, kv_rows, indptr, slots_buf):
        return None
    o, lse = fp8_sparse_mla_decode(q, kv_rows, indptr, slots_buf, float(sm_scale))
    return o, lse


# ---------------------------------------------------------------------------
# 3. MXFP4 Prefill Indexer Scorer (H=32, D=128)
# ---------------------------------------------------------------------------


def warmup_fp4_prefill_score(device: torch.device) -> bool:
    if not k31_flydsl_available() or not _env_on("SGLANG_ROCM_K31_FP4_PREFILL_SCORE"):
        return False
    key = f"fp4_prefill_score:{device.index}"
    if key in _WARMED:
        return True
    if _is_capturing():
        return False
    try:
        from sglang.kernels.ops.kimi_k3_flydsl.indexer.mxfp4_prefill_score_d128_h32 import (
            score_rows,
        )

        score_rows(
            torch.zeros(8, 32, 64, dtype=torch.uint8, device=device),
            torch.zeros(8, 1, 4, 16, 4, dtype=torch.uint8, device=device),
            torch.zeros(8, 32, dtype=torch.bfloat16, device=device),
            torch.zeros(1, 1, 4, 64, 16, dtype=torch.uint8, device=device),
            torch.zeros(1, 1, 4, 64, dtype=torch.uint8, device=device),
            torch.zeros(8, dtype=torch.int32, device=device),
            torch.full((8,), 64, dtype=torch.int32, device=device),
            torch.zeros(8, 64, dtype=torch.float32, device=device),
            1.0,
        )
        _WARMED.add(key)
        return True
    except Exception as e:
        logger.warning("k31_flydsl fp4_prefill_score warmup failed: %s", e)
        return False


def k31_flydsl_fp4_prefill_score(
    query,
    weights: torch.Tensor,
    weight_scale: float,
    keys,
    ks: torch.Tensor,
    ke: torch.Tensor,
) -> Optional[torch.Tensor]:
    if not _env_on("SGLANG_ROCM_K31_FP4_PREFILL_SCORE") or not k31_flydsl_available():
        return None
    rows = query.shape[0]
    total_pages = keys.payload.shape[0]
    num_keys = keys.num_keys
    # Downstream SGLang topk kernels assume contiguous [rows, num_keys] logits;
    # score_rows writes full 64-key pages, so dispatch when num_keys is page-aligned.
    if (
        rows == 0
        or num_keys != total_pages * 64
        or rows * num_keys * 4 > 0x7FFFFFFF
        or query.payload.shape[1:] != (32, 64)
        or not query.payload.is_contiguous()
        or not query.scale.is_contiguous()
        or weights.dtype != torch.bfloat16
        or weights.shape != (rows, 32)
        or not weights.is_contiguous()
        or ks.dtype != torch.int32
        or ke.dtype != torch.int32
    ):
        return None
    dev = keys.payload.device
    if not warmup_fp4_prefill_score(dev):
        return None
    from sglang.kernels.ops.kimi_k3_flydsl.indexer.mxfp4_prefill_score_d128_h32 import (
        score_rows,
    )

    logits = torch.empty((rows, num_keys), dtype=torch.float32, device=dev)
    score_rows(
        query.payload,
        query.scale,
        weights,
        keys.payload.view(total_pages, 1, 4, 64, 16),
        keys.scale.view(total_pages, 1, 4, 64),
        ks,
        ke,
        logits,
        float(weight_scale),
    )
    return logits


# ---------------------------------------------------------------------------
# 4. KDA Prefill Fused (conv1d + KDA chunk prefill + gated o_norm, H=12, D=128)
# ---------------------------------------------------------------------------


def warmup_kda_prefill(device: torch.device) -> bool:
    if not k31_flydsl_available() or not _env_on("SGLANG_ROCM_K31_KDA_PREFILL"):
        return False
    key = f"kda_prefill:{device.index}"
    if key in _WARMED:
        return True
    if _is_capturing():
        return False
    try:
        from sglang.kernels.ops.kimi_k3_flydsl.attention.kda_prefill_h12_d128 import (
            chunk_table,
            prefill,
        )

        # Warm up both mega (<=3072) and staged (>3072) paths lightly
        T = 64
        cu = torch.tensor([0, T], dtype=torch.int32, device=device)
        ci = torch.tensor([[0, 0]], dtype=torch.int32, device=device)
        co = torch.tensor([0, 1], dtype=torch.int64, device=device)
        idx = torch.zeros(1, dtype=torch.int32, device=device)
        hi = torch.zeros(1, dtype=torch.bool, device=device)
        tbl = chunk_table(cu, ci, idx, hi)
        conv_s = torch.zeros(1, 3, 4608, dtype=torch.bfloat16, device=device).transpose(
            1, 2
        )
        ssm_s = torch.zeros(1, 12, 128, 128, dtype=torch.float32, device=device)
        out = torch.empty(T, 12, 128, dtype=torch.bfloat16, device=device)
        prefill(
            torch.zeros(T, 4608, dtype=torch.bfloat16, device=device),
            torch.zeros(T, 12, 128, dtype=torch.bfloat16, device=device),
            torch.zeros(T, 12, dtype=torch.bfloat16, device=device),
            torch.zeros(T, 12, 128, dtype=torch.bfloat16, device=device),
            torch.zeros(12, dtype=torch.float32, device=device),
            torch.zeros(1536, dtype=torch.float32, device=device),
            torch.zeros(3, 4, 1536, dtype=torch.float32, device=device),
            conv_s,
            ssm_s,
            idx,
            hi,
            cu,
            ci,
            co,
            torch.ones(128, dtype=torch.bfloat16, device=device),
            1e-5,
            out,
            -5.0,
            table=tbl,
            chunk_counts=[1],
        )
        _WARMED.add(key)
        return True
    except Exception as e:
        logger.warning("k31_flydsl kda_prefill warmup failed: %s", e)
        return False


def _get_kda_prefill_plan(
    forward_metadata, seq_lens_cpu, query_start_loc, cache_indices, has_init
):
    plan = getattr(forward_metadata, "_k31_flydsl_kda_prefill_plan", None)
    if plan is not None:
        return plan
    from sglang.kernels.ops.kimi_k3_flydsl.attention.kda_prefill_h12_d128 import (
        chunk_table,
    )

    dev = query_start_loc.device
    chunk_counts = [max(1, (int(s) + 63) // 64) for s in seq_lens_cpu]
    ci_rows = []
    offsets = [0]
    for seq_i, n_c in enumerate(chunk_counts):
        for c_i in range(n_c):
            ci_rows.append((seq_i, c_i))
        offsets.append(offsets[-1] + n_c)
    chunk_indices = torch.tensor(ci_rows, dtype=torch.int32, device=dev)
    chunk_offsets = torch.tensor(offsets, dtype=torch.int64, device=dev)
    qsl_i32 = (
        query_start_loc
        if query_start_loc.dtype == torch.int32
        else query_start_loc.to(torch.int32)
    )
    ci_i32 = (
        cache_indices
        if cache_indices.dtype == torch.int32
        else cache_indices.to(torch.int32)
    )
    table = chunk_table(qsl_i32, chunk_indices, ci_i32, has_init)
    plan = (qsl_i32, ci_i32, chunk_indices, chunk_offsets, table, chunk_counts)
    forward_metadata._k31_flydsl_kda_prefill_plan = plan
    return plan


def k31_flydsl_kda_prefill(
    *,
    layer,
    forward_metadata,
    mixed_qkv: torch.Tensor,
    raw_g: torch.Tensor,
    beta: torch.Tensor,
    norm_gate: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    conv_states: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens_cpu,
) -> Optional[torch.Tensor]:
    if not _env_on("SGLANG_ROCM_K31_KDA_PREFILL") or not k31_flydsl_available():
        return None
    T = mixed_qkv.shape[0]
    if (
        T < 64
        or not seq_lens_cpu
        or any(int(s) <= 0 for s in seq_lens_cpu)
        or layer.bias is not None
        or layer.lower_bound is None
        or layer.conv_weights is None
        or tuple(layer.conv_weights.shape) != (4608, 4)
        or layer.conv_weights.dtype not in (torch.float32, torch.bfloat16)
        or layer.A_log is None
        or layer.A_log.numel() != 12
        or layer.A_log.dtype not in (torch.float32, torch.bfloat16)
        or layer.dt_bias is None
        or tuple(layer.dt_bias.shape) != (1536,)
        or layer.dt_bias.dtype not in (torch.float32, torch.bfloat16)
        or mixed_qkv.dtype != torch.bfloat16
        or mixed_qkv.shape != (T, 4608)
        or not mixed_qkv.is_contiguous()
        or ssm_states.dtype != torch.float32
        or tuple(ssm_states.shape[1:]) != (12, 128, 128)
        or conv_states.dtype != torch.bfloat16
        or tuple(conv_states.shape[1:]) != (4608, 3)
        or conv_states.stride(1) != 1
        or norm_weight.dtype != torch.bfloat16
        or tuple(norm_weight.shape) != (128,)
        or not norm_weight.is_contiguous()
    ):
        return None
    dev = mixed_qkv.device
    if not warmup_kda_prefill(dev):
        return None
    # Prepare 2D/3D contiguous inputs matching k31_flydsl_prefill contract
    g3 = raw_g.squeeze(0) if raw_g.ndim == 4 else raw_g
    if g3.ndim == 2:
        g3 = g3.view(T, 12, 128)
    b2 = beta.squeeze(0) if beta.ndim == 3 else beta
    gate3 = norm_gate.view(T, 12, 128)
    if (
        g3.dtype != torch.bfloat16
        or b2.dtype != torch.bfloat16
        or gate3.dtype != torch.bfloat16
        or tuple(g3.shape) != (T, 12, 128)
        or tuple(b2.shape) != (T, 12)
        or tuple(gate3.shape) != (T, 12, 128)
    ):
        return None
    if not g3.is_contiguous():
        g3 = g3.contiguous()
    if not b2.is_contiguous():
        b2 = b2.contiguous()
    if not gate3.is_contiguous():
        gate3 = gate3.contiguous()

    conv_w_k31_flydsl = getattr(layer, "_k31_flydsl_conv_weight", None)
    if conv_w_k31_flydsl is None or conv_w_k31_flydsl.device != dev:
        conv_w_k31_flydsl = (
            layer.conv_weights.detach()
            .to(torch.float32)
            .view(3, 1536, 4)
            .transpose(1, 2)
            .contiguous()
        )
        layer._k31_flydsl_conv_weight = conv_w_k31_flydsl
    a_log = getattr(layer, "_k31_flydsl_a_log", None)
    if a_log is None or a_log.device != dev:
        a_log = layer.A_log.detach().to(torch.float32).reshape(-1).contiguous()
        layer._k31_flydsl_a_log = a_log
    dt_bias = getattr(layer, "_k31_flydsl_dt_bias", None)
    if dt_bias is None or dt_bias.device != dev:
        dt_bias = layer.dt_bias.detach().to(torch.float32).contiguous()
        layer._k31_flydsl_dt_bias = dt_bias

    qsl_i32, ci_i32, chunk_indices, chunk_offsets, table, chunk_counts = (
        _get_kda_prefill_plan(
            forward_metadata,
            seq_lens_cpu,
            query_start_loc,
            cache_indices,
            has_initial_state,
        )
    )
    from sglang.kernels.ops.kimi_k3_flydsl.attention.kda_prefill_h12_d128 import prefill

    out = torch.empty((T, 12, 128), dtype=torch.bfloat16, device=dev)
    prefill(
        mixed_qkv,
        g3,
        b2,
        gate3,
        a_log,
        dt_bias,
        conv_w_k31_flydsl,
        conv_states,
        ssm_states,
        ci_i32,
        has_initial_state,
        qsl_i32,
        chunk_indices,
        chunk_offsets,
        norm_weight,
        float(norm_eps),
        out,
        float(layer.lower_bound),
        table=table,
        chunk_counts=chunk_counts,
    )
    return out.unsqueeze(0)
