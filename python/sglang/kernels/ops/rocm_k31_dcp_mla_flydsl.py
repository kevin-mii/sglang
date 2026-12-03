"""ROCm gfx950 Kimi-K3.1-Pro DCP8 MLA + DSA Indexer FlyDSL kernel bridge (in-tree FlyDSL).

Standalone, env-gated, HIP-graph-safe wrappers and warmup helpers for verified
MI355X (gfx950) Kimi-K3.1-Pro normal-path (non-monokernel) kernels from
in-tree FlyDSL:

  1. `k31_flydsl_dcp8_lse_combine_vup` (`attention/dcp8_lse_combine_vup_mla_h12_kv512`):
     Fuses W_UV up-projection + DCP8 xGMI push + LSE-weighted combine + optional
     sigmoid(gate) multiply into ONE launch (replaces `_dcp_project_partials` +
     `dcp_ipc_a2a_hip` + `dcp_lse_combine_triton` + `mla_output_gate`).
     Native cap: T <= 256 (decode BS=1..48 + verify C16/C24/C32; optional
     2-chunk mode for T > 256 when `seq_lens is None`).

  2. `k31_flydsl_dcp8_q_bproj_wuk_gather` (`attention/dcp8_q_bproj_wuk_gather_h96_kv512`):
     Fuses local q_b projection (1/8 weight reads vs replicated q_b_proj!) +
     DCP8 xGMI push + all-96-head W_UK absorption into ONE launch (mode="q"),
     writing contiguous `[M, 96, 576]` bf16 (zero-copy view for
     `k31_flydsl_sparse_mla_decode`) and/or pre-quantized hi/lo FP8 `out_q8`
     `[M, 96, 1168]` uint8. Also supports mode="latent" (2 launches, local 12-head
     W_UK only). Native cap: M <= 256 (optional 2-chunk mode for M > 256).

  3. `k31_flydsl_qkv_a_norm_kv_insert` (`attention/dsa_prologue_qkv_a_norm_kv_insert_h7168`):
     Fuses q_a RMSNorm (1536) + kv_a RMSNorm (512) + 656B `fp8_ds_mla` KV-cache
     insert (power-of-two fp32 tile scales, NoPE k_pe, DCP-localized int64 slots
     where slot < 0 skips) into ONE launch. No MAX_M cap (covers C16..C48
     M=384 and prefill).

  4. `k31_flydsl_fp4_paged_score_topk` (`indexer/mxfp4_paged_score_topk_d128_h32_top2048`):
     Fuses MXFP4 paged indexer scoring + per-row local top-2048 into ONE launch.
     Requires merged `[pages, 64, 68]` uint8 index cache (`stride(0) >= 4352`),
     `rows <= 256`, `max_query_len <= 6`, `width <= 131072`. Opt-in (`default=0`)
     because SGLang's current `Fp4IndexKeyCache` stores split `[pages, 4096]`
     and `[pages, 256]` tensors; ready to activate once a merged cache or
     dual-stride scorer is wired.
     NOTE: `indexer/q_rope_mxfp4_quant_h32_d128_rot64` is NOT wrapped for K3.1
     because Kimi-K3.1 DSA is NoPE (`skip_rope=True`) and uses AITER row-group
     scales `[T, 1, 4, 16, 4]` rather than flat `[T, 32, 4]`.

  5. `k31_flydsl_fp4_prefill_topk` (`indexer/mxfp4_prefill_topk_d128_h32_top2048`):
     Exact prefill top-2048 select over fp32 logits tiles `[rows, width]` with
     window `[ks, ke)`. Length-gated by `SGLANG_ROCM_K31_FP4_PREFILL_TOPK_MIN_WIDTH`
     (default 65536) so short contexts (e.g., 34K) stay on SGLang's single-launch
     `coop_topk`/`topk_v2` while long contexts (e.g., 128K high chunks) get the
     1.2x-1.7x streaming speedup.

All IPC communicators (`DcpVupCombine`, `QueryGatherComm`) and FlyDSL kernels
MUST be initialized and warmed up collectively across all 8 DCP ranks BEFORE
HIP-graph capture. If an un-initialized or un-warmed path is encountered during
graph capture, every dispatch helper returns `None` to fall back safely.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional, Tuple, Union

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from sglang.srt.utils import is_gfx95_supported

logger = logging.getLogger(__name__)

_IS_GFX95 = is_gfx95_supported()
_FLYDSL_AVAILABLE: Optional[bool] = None

# Fixed Kimi-K3.1-Pro TP8 / DCP8 geometry constants.
DCP8_WORLD = 8
MLA_NUM_HEADS = 96
MLA_HEADS_PER_RANK = 12
MLA_Q_LORA_RANK = 1536
MLA_KV_LORA_RANK = 512
MLA_QK_NOPE_DIM = 128
MLA_QK_ROPE_DIM = 64
MLA_V_HEAD_DIM = 128
MLA_Q_B_LOCAL_OUT = MLA_HEADS_PER_RANK * (MLA_QK_NOPE_DIM + MLA_QK_ROPE_DIM)  # 2304
MLA_QKV_A_MIN_COLS = MLA_Q_LORA_RANK + MLA_KV_LORA_RANK + MLA_QK_ROPE_DIM  # 2112
FP8_DS_MLA_RECORD_BYTES = 656
FP8_DS_MLA_PAGE_SIZE = 64
Q8_RECORD_BYTES = 1168

INDEXER_HEADS = 32
INDEXER_HEAD_DIM = 128
INDEXER_TOPK = 2048
INDEXER_PAGE_SIZE = 64
INDEXER_MERGED_PAGE_BYTES = 4352  # 64 * 68

DCP_VUP_MAX_TOKENS = 256
DCP_Q_GATHER_MAX_ROWS = 256
FP4_PAGED_SCORE_TOPK_MAX_ROWS = 256
FP4_PAGED_SCORE_TOPK_MAX_QLEN = 6
FP4_PAGED_SCORE_TOPK_MAX_WIDTH = 131072

# Module-level state (created outside HIP-graph capture).
_VUP_COMBINE_COMMS: dict[tuple[int, bool], Any] = {}
_VUP_COMBINE_WARMED: set[tuple[int, bool, bool]] = set()

_Q_GATHER_COMMS: dict[tuple[int, str], Any] = {}
_Q_GATHER_WARMED: set[tuple[int, str, str]] = set()

_WARMED: set[str] = set()


def _env_on(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).lower() not in ("0", "false", "no", "off")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Invalid integer for %s=%r; using %d", name, raw, default)
        return default


def _dev_idx(device: Optional[torch.device]) -> int:
    if device is None:
        return torch.cuda.current_device()
    dev = torch.device(device)
    return dev.index if dev.index is not None else torch.cuda.current_device()


def _is_capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def k31_dcp_mla_available() -> bool:
    """True when running on gfx950 and in-tree FlyDSL is importable."""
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


def _extract_dcp_group_info(dcp_group) -> Optional[Tuple[int, int, Any]]:
    """Return `(world_size, rank_in_group, cpu_group)` from a SGLang GroupCoordinator
    or raw torch.distributed ProcessGroup."""
    if dcp_group is None:
        return None
    if hasattr(dcp_group, "cpu_group") and hasattr(dcp_group, "world_size"):
        return (
            int(dcp_group.world_size),
            int(dcp_group.rank_in_group),
            dcp_group.cpu_group,
        )
    if dist.is_available() and dist.is_initialized():
        try:
            world = dist.get_world_size(dcp_group)
            rank = dist.get_rank(dcp_group)
            return int(world), int(rank), dcp_group
        except Exception:
            return None
    return None


# ---------------------------------------------------------------------------
# 1. DCP8 LSE Combine + W_UV Up-Projection (+ optional sigmoid output gate)
#    (`kimi_k3_flydsl.attention.dcp8_lse_combine_vup_mla_h12_kv512`)
# ---------------------------------------------------------------------------


def prepare_dcp_w_uv_t(w_vc_qrep: torch.Tensor) -> torch.Tensor:
    """Convert SGLang's replicated `w_vc_qrep` `[96, 512, 128]` bf16 (DCP-rank-major)
    into the transposed `[96, 128, 512]` bf16 layout expected by `dcp8_lse_combine_vup`.

    Call once post-load (or after weight reload via `bind_or_assign`) so captured
    HIP graphs keep stable addresses.
    """
    if (
        w_vc_qrep.shape != (MLA_NUM_HEADS, MLA_KV_LORA_RANK, MLA_V_HEAD_DIM)
        or w_vc_qrep.dtype != torch.bfloat16
    ):
        raise ValueError(
            "prepare_dcp_w_uv_t expects bf16 [96, 512, 128], got "
            f"{tuple(w_vc_qrep.shape)} {w_vc_qrep.dtype}"
        )
    return w_vc_qrep.transpose(1, 2).contiguous()


def init_dcp_vup_combine(
    dcp_group,
    device: Optional[torch.device] = None,
    *,
    max_tokens: int = DCP_VUP_MAX_TOKENS,
    is_lse_base_on_e: bool = True,
    warm_ungated: bool = True,
    warm_gated: bool = True,
) -> bool:
    """Collectively initialize `DcpVupCombine` across all 8 DCP ranks and warm up
    all 16 token tiers (16..max_tokens) BEFORE HIP-graph capture.

    Every rank in `dcp_group` MUST call this in the same order on the decode stream.
    """
    if (
        not _env_on("SGLANG_ROCM_K31_DCP_VUP_COMBINE")
        or not k31_dcp_mla_available()
        or _is_capturing()
    ):
        return False
    info = _extract_dcp_group_info(dcp_group)
    if info is None:
        return False
    world, rank, cpu_group = info
    if world != DCP8_WORLD or not (1 <= max_tokens <= DCP_VUP_MAX_TOKENS):
        return False
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    key = (_dev_idx(dev), bool(is_lse_base_on_e))
    try:
        from sglang.kernels.ops.kimi_k3_flydsl.attention.dcp8_lse_combine_vup_mla_h12_kv512 import (
            DcpVupCombine,
            dcp8_lse_combine_vup,
        )

        comm = _VUP_COMBINE_COMMS.get(key)
        if comm is None:
            comm = DcpVupCombine(
                rank=rank,
                group=cpu_group,
                device=dev,
                max_tokens=max_tokens,
                is_lse_base_on_e=bool(is_lse_base_on_e),
            )
            _VUP_COMBINE_COMMS[key] = comm

        # Warm up both ungated and gated modes (16 token tiers each) outside capture.
        modes_to_warm = []
        if warm_ungated and (key[0], key[1], False) not in _VUP_COMBINE_WARMED:
            modes_to_warm.append(False)
        if (
            warm_gated
            and _env_on("SGLANG_ROCM_K31_DCP_VUP_COMBINE_GATE")
            and (key[0], key[1], True) not in _VUP_COMBINE_WARMED
        ):
            modes_to_warm.append(True)

        if modes_to_warm:
            n = min(16, comm.max_tokens)
            x = torch.zeros(
                (n, MLA_NUM_HEADS, MLA_KV_LORA_RANK), dtype=torch.bfloat16, device=dev
            )
            lse = torch.full(
                (n, MLA_NUM_HEADS), float("-inf"), dtype=torch.float32, device=dev
            )
            w_uv_t = torch.zeros(
                (MLA_NUM_HEADS, MLA_V_HEAD_DIM, MLA_KV_LORA_RANK),
                dtype=torch.bfloat16,
                device=dev,
            )
            out = torch.empty(
                (n, MLA_HEADS_PER_RANK, MLA_V_HEAD_DIM),
                dtype=torch.bfloat16,
                device=dev,
            )
            for gated in modes_to_warm:
                gate = (
                    torch.zeros(
                        (n, MLA_HEADS_PER_RANK * MLA_V_HEAD_DIM),
                        dtype=torch.bfloat16,
                        device=dev,
                    )
                    if gated
                    else None
                )
                dcp8_lse_combine_vup(comm, x, lse, w_uv_t, out, gate=gate)
                _VUP_COMBINE_WARMED.add((key[0], key[1], gated))
            torch.cuda.synchronize(dev)
            dist.barrier(group=cpu_group)
        return True
    except Exception as e:
        logger.warning("k31_flydsl dcp8_lse_combine_vup init/warmup failed: %s", e)
        return False


def dcp_vup_combine_ready(
    device: Optional[torch.device] = None,
    *,
    is_lse_base_on_e: bool = True,
    gated: bool = False,
) -> bool:
    """True if `DcpVupCombine` is initialized and warmed for this `(device, base_e, gated)`."""
    idx = _dev_idx(device)
    return (idx, bool(is_lse_base_on_e)) in _VUP_COMBINE_COMMS and (
        idx,
        bool(is_lse_base_on_e),
        bool(gated),
    ) in _VUP_COMBINE_WARMED


def k31_flydsl_dcp8_lse_combine_vup(
    attn_out: torch.Tensor,
    lse: torch.Tensor,
    w_uv_t: torch.Tensor,
    *,
    is_lse_base_on_e: bool = True,
    gate: Optional[torch.Tensor] = None,
    seq_lens: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Fused DCP8 W_UV up-projection + xGMI push + LSE combine (+ optional sigmoid gate).

    Args:
        attn_out: `[T, >=96, 512]` bf16 partial latent attention output (stride(2)==1,
            stride(0) and stride(1) even).
        lse: `[T, >=96]` fp32 partial LSE (base-e if `is_lse_base_on_e=True`).
        w_uv_t: `[96, 128, 512]` bf16 contiguous (`prepare_dcp_w_uv_t(w_vc_qrep)`).
        is_lse_base_on_e: Must match the communicator created by `init_dcp_vup_combine`.
        gate: Optional `[T, 1536]` bf16 contiguous output gate; when provided and
            `SGLANG_ROCM_K31_DCP_VUP_COMBINE_GATE=1`, fuses `bf16(combine * sigmoid(gate))`.
        seq_lens / query_start_loc: Optional int32 shard masks (pass None when empty
            shards already have `lse = -inf`, as SGLang's sparse MLA decode produces).
        out: Optional preallocated `[T, 12, 128]` bf16 contiguous output buffer.

    Returns:
        `[T, 12, 128]` bf16 combined & up-projected heads for this rank, or `None`
        to fall back to SGLang's standard `_dcp_project_partials + dcp_a2a_lse_reduce`.
    """
    if not _env_on("SGLANG_ROCM_K31_DCP_VUP_COMBINE") or not k31_dcp_mla_available():
        return None
    if gate is not None and not _env_on("SGLANG_ROCM_K31_DCP_VUP_COMBINE_GATE"):
        return None
    if (
        attn_out.ndim != 3
        or attn_out.dtype != torch.bfloat16
        or attn_out.shape[1] < MLA_NUM_HEADS
        or attn_out.shape[2] != MLA_KV_LORA_RANK
        or attn_out.stride(2) != 1
        or attn_out.stride(0) % 2 != 0
        or attn_out.stride(1) % 2 != 0
    ):
        return None
    m = attn_out.shape[0]
    if m == 0:
        return (
            out
            if out is not None
            else attn_out.new_empty((0, MLA_HEADS_PER_RANK, MLA_V_HEAD_DIM))
        )
    if (
        lse.ndim != 2
        or lse.dtype != torch.float32
        or lse.shape[0] != m
        or lse.shape[1] < MLA_NUM_HEADS
    ):
        return None
    if (
        w_uv_t.shape != (MLA_NUM_HEADS, MLA_V_HEAD_DIM, MLA_KV_LORA_RANK)
        or w_uv_t.dtype != torch.bfloat16
        or not w_uv_t.is_contiguous()
    ):
        return None
    if gate is not None and (
        gate.shape != (m, MLA_HEADS_PER_RANK * MLA_V_HEAD_DIM)
        or gate.dtype != torch.bfloat16
        or not gate.is_contiguous()
    ):
        return None
    if (seq_lens is None) != (query_start_loc is None):
        return None
    if seq_lens is not None and (
        seq_lens.dtype != torch.int32 or query_start_loc.dtype != torch.int32
    ):
        return None

    idx = _dev_idx(attn_out.device)
    base_e = bool(is_lse_base_on_e)
    gated = gate is not None
    comm = _VUP_COMBINE_COMMS.get((idx, base_e))
    if comm is None or (idx, base_e, gated) not in _VUP_COMBINE_WARMED:
        return None

    allow_chunk = (
        m > comm.max_tokens
        and seq_lens is None
        and _env_on("SGLANG_ROCM_K31_DCP_VUP_COMBINE_CHUNK", "0")
    )
    if m > comm.max_tokens and not allow_chunk:
        return None

    if out is None:
        out = attn_out.new_empty((m, MLA_HEADS_PER_RANK, MLA_V_HEAD_DIM))
    elif (
        out.shape != (m, MLA_HEADS_PER_RANK, MLA_V_HEAD_DIM)
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
    ):
        return None

    from sglang.kernels.ops.kimi_k3_flydsl.attention.dcp8_lse_combine_vup_mla_h12_kv512 import (
        dcp8_lse_combine_vup,
    )

    if m <= comm.max_tokens:
        dcp8_lse_combine_vup(
            comm,
            attn_out,
            lse,
            w_uv_t,
            out,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            gate=gate,
        )
        return out

    # Optional chunked execution for M > max_tokens (e.g. C48 M=288..384) when
    # rows are independent (seq_lens is None).
    step = comm.max_tokens
    for s in range(0, m, step):
        e = min(s + step, m)
        dcp8_lse_combine_vup(
            comm,
            attn_out[s:e],
            lse[s:e],
            w_uv_t,
            out[s:e],
            gate=None if gate is None else gate[s:e],
        )
    return out


# ---------------------------------------------------------------------------
# 2. DCP8 Fused q_b_proj + W_UK Absorb + All-Gather
#    (`kimi_k3_flydsl.attention.dcp8_q_bproj_wuk_gather_h96_kv512`)
# ---------------------------------------------------------------------------


def prepare_dcp_q_gather_weights(
    q_b_local_weight: torch.Tensor,
    w_uk_weight: torch.Tensor,
    *,
    mode: str = "q",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack load-time MFMA operand tiles for `dcp8_q_bproj_wuk_gather_h96_kv512`.

    Args:
        q_b_local_weight: This rank's local `q_b_proj.weight` `[2304, 1536]` bf16.
        w_uk_weight: For `mode="q"`, replicated `w_kc_qrep` `[96, 128, 512]` bf16
            (DCP-rank-major). For `mode="latent"`, local `w_kc` `[12, 128, 512]` bf16.

    Returns:
        `(packed_q_b, packed_w_uk)` ready for `k31_flydsl_dcp8_q_bproj_wuk_gather`.
    """
    if mode not in ("q", "latent"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'q' or 'latent'")
    expected_heads = MLA_NUM_HEADS if mode == "q" else MLA_HEADS_PER_RANK
    if (
        q_b_local_weight.shape != (MLA_Q_B_LOCAL_OUT, MLA_Q_LORA_RANK)
        or q_b_local_weight.dtype != torch.bfloat16
    ):
        raise ValueError(
            "q_b_local_weight must be bf16 [2304, 1536], got "
            f"{tuple(q_b_local_weight.shape)} {q_b_local_weight.dtype}"
        )
    if (
        w_uk_weight.shape != (expected_heads, MLA_QK_NOPE_DIM, MLA_KV_LORA_RANK)
        or w_uk_weight.dtype != torch.bfloat16
    ):
        raise ValueError(
            f"w_uk_weight for mode={mode!r} must be bf16 "
            f"[{expected_heads}, 128, 512], got {tuple(w_uk_weight.shape)} {w_uk_weight.dtype}"
        )
    from sglang.kernels.ops.kimi_k3_flydsl.attention.dcp8_q_bproj_wuk_gather_h96_kv512 import (
        pack_q_b,
        pack_w_uk,
    )

    return pack_q_b(q_b_local_weight.contiguous()), pack_w_uk(w_uk_weight.contiguous())


def init_dcp_q_gather(
    dcp_group,
    device: Optional[torch.device] = None,
    *,
    mode: str = "q",
    warm_bf16: bool = True,
    warm_q8: bool = False,
    warm_both: bool = False,
) -> bool:
    """Collectively initialize `QueryGatherComm` across all 8 DCP ranks and warm up
    all row tiers (16..256) BEFORE HIP-graph capture.

    Every rank in `dcp_group` MUST call this in the same order on the decode stream.
    """
    if (
        not _env_on("SGLANG_ROCM_K31_DCP_Q_GATHER")
        or not k31_dcp_mla_available()
        or _is_capturing()
    ):
        return False
    if mode not in ("q", "latent"):
        return False
    info = _extract_dcp_group_info(dcp_group)
    if info is None:
        return False
    world, rank, cpu_group = info
    if world != DCP8_WORLD:
        return False
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    key = (_dev_idx(dev), mode)
    try:
        from sglang.kernels.ops.kimi_k3_flydsl.attention.dcp8_q_bproj_wuk_gather_h96_kv512 import (
            QueryGatherComm,
            q_b_allgather_wuk_all_heads,
            q_b_wuk_allgather_latent,
        )

        comm = _Q_GATHER_COMMS.get(key)
        if comm is None:
            comm = QueryGatherComm(rank=rank, group=cpu_group, device=dev, mode=mode)
            _Q_GATHER_COMMS[key] = comm

        q_a = torch.zeros((16, MLA_Q_LORA_RANK), dtype=torch.bfloat16, device=dev)
        w_qb = torch.zeros(
            (MLA_Q_B_LOCAL_OUT, MLA_Q_LORA_RANK), dtype=torch.bfloat16, device=dev
        )
        if mode == "latent":
            wkey = (key[0], "latent", "bf16")
            if wkey not in _Q_GATHER_WARMED:
                w_uk = torch.zeros(
                    (MLA_HEADS_PER_RANK * MLA_QK_NOPE_DIM * MLA_KV_LORA_RANK,),
                    dtype=torch.bfloat16,
                    device=dev,
                )
                q_b_wuk_allgather_latent(comm, q_a, w_qb, w_uk)
                _Q_GATHER_WARMED.add(wkey)
                torch.cuda.synchronize(dev)
                dist.barrier(group=cpu_group)
            return True

        # mode == "q"
        out_modes = []
        if warm_bf16 and (key[0], "q", "bf16") not in _Q_GATHER_WARMED:
            out_modes.append("bf16")
        if (
            warm_q8
            and _env_on("SGLANG_ROCM_K31_DCP_Q_GATHER_FP8", "0")
            and (key[0], "q", "q8") not in _Q_GATHER_WARMED
        ):
            out_modes.append("q8")
        if (
            warm_both
            and _env_on("SGLANG_ROCM_K31_DCP_Q_GATHER_FP8", "0")
            and (key[0], "q", "both") not in _Q_GATHER_WARMED
        ):
            out_modes.append("both")

        if out_modes:
            w_uk96 = torch.zeros(
                (MLA_NUM_HEADS * MLA_QK_NOPE_DIM * MLA_KV_LORA_RANK,),
                dtype=torch.bfloat16,
                device=dev,
            )
            out_bf16 = torch.empty(
                (16, MLA_NUM_HEADS, MLA_KV_LORA_RANK + MLA_QK_ROPE_DIM),
                dtype=torch.bfloat16,
                device=dev,
            )
            out_q8 = torch.empty(
                (16, MLA_NUM_HEADS, Q8_RECORD_BYTES), dtype=torch.uint8, device=dev
            )
            for om in out_modes:
                if om == "bf16":
                    q_b_allgather_wuk_all_heads(comm, q_a, w_qb, w_uk96, out=out_bf16)
                elif om == "q8":
                    q_b_allgather_wuk_all_heads(comm, q_a, w_qb, w_uk96, out_q8=out_q8)
                else:
                    q_b_allgather_wuk_all_heads(
                        comm, q_a, w_qb, w_uk96, out=out_bf16, out_q8=out_q8
                    )
                _Q_GATHER_WARMED.add((key[0], "q", om))
            torch.cuda.synchronize(dev)
            dist.barrier(group=cpu_group)
        return True
    except Exception as e:
        logger.warning(
            "k31_flydsl dcp8_q_bproj_wuk_gather (%s) init/warmup failed: %s", mode, e
        )
        return False


def close_dcp_q_gather(device: Optional[torch.device] = None) -> None:
    """Collectively close all `QueryGatherComm` instances on `device` (tests/shutdown)."""
    idx = _dev_idx(device)
    for key in [k for k in _Q_GATHER_COMMS if k[0] == idx]:
        comm = _Q_GATHER_COMMS.pop(key)
        try:
            comm.close()
        except Exception as e:
            logger.warning("Failed to close QueryGatherComm %s: %s", key, e)


def dcp_q_gather_ready(
    device: Optional[torch.device] = None,
    *,
    mode: str = "q",
    out_mode: str = "bf16",
) -> bool:
    """True if `QueryGatherComm` is initialized and warmed for `(device, mode, out_mode)`."""
    idx = _dev_idx(device)
    return (idx, mode) in _Q_GATHER_COMMS and (idx, mode, out_mode) in _Q_GATHER_WARMED


def k31_flydsl_dcp8_q_bproj_wuk_gather(
    q_a: torch.Tensor,
    packed_w_qb: torch.Tensor,
    packed_w_uk: torch.Tensor,
    *,
    mode: str = "q",
    return_bf16: bool = True,
    return_q8: bool = False,
    out: Optional[torch.Tensor] = None,
    out_q8: Optional[torch.Tensor] = None,
) -> Optional[
    Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        torch.Tensor,
    ]
]:
    """Fused DCP8 q_b_proj + W_UK absorb + all-gather over 8 ranks.

    In `mode="q"` (default, 1 launch, recommended):
        - If `return_bf16=True, return_q8=False`: returns `(q_nope_out, q_pe)`,
          zero-copy slices of contiguous `[M, 96, 576]` bf16 (`q_nope_out` is
          `[:, :, :512]`, `q_pe` is `[:, :, 512:]`), so `rocm_k31_k31_flydsl._reconstruct_q_576`
          takes its zero-copy fast path without any `torch.cat`!
        - If `return_bf16=False, return_q8=True`: returns `out_q8` uint8 `[M, 96, 1168]`
          (the pre-quantized hi/lo FP8 record for `fp8_sparse_mla_decode(..., q8=out_q8)`).
        - If `return_bf16=True, return_q8=True`: returns `(q_nope_out, q_pe, out_q8)`.

    In `mode="latent"` (2 launches, fallback when replicated `w_uk96` is unavailable):
        - Returns `(q_nope_out, q_pe)` views into the communicator's gather buffer
          (valid until the next call on this communicator).

    Returns `None` if disabled, not warmed, or inputs do not match constraints.
    """
    if not _env_on("SGLANG_ROCM_K31_DCP_Q_GATHER") or not k31_dcp_mla_available():
        return None
    if mode not in ("q", "latent"):
        return None
    if return_q8 and (
        mode != "q" or not _env_on("SGLANG_ROCM_K31_DCP_Q_GATHER_FP8", "0")
    ):
        return None
    if not return_bf16 and not return_q8:
        return None
    if (
        q_a.ndim != 2
        or q_a.dtype != torch.bfloat16
        or q_a.shape[1] != MLA_Q_LORA_RANK
        or q_a.stride(1) != 1
        or q_a.stride(0) % 8 != 0
    ):
        return None
    m = q_a.shape[0]
    if m == 0:
        return None
    expected_heads = MLA_NUM_HEADS if mode == "q" else MLA_HEADS_PER_RANK
    if (
        packed_w_qb.dtype != torch.bfloat16
        or not packed_w_qb.is_contiguous()
        or packed_w_qb.numel() != MLA_Q_B_LOCAL_OUT * MLA_Q_LORA_RANK
        or packed_w_uk.dtype != torch.bfloat16
        or not packed_w_uk.is_contiguous()
        or packed_w_uk.numel() != expected_heads * MLA_QK_NOPE_DIM * MLA_KV_LORA_RANK
    ):
        return None

    out_mode = (
        "bf16"
        if (return_bf16 and not return_q8)
        else "q8"
        if (return_q8 and not return_bf16)
        else "both"
    )
    idx = _dev_idx(q_a.device)
    comm = _Q_GATHER_COMMS.get((idx, mode))
    if comm is None or (idx, mode, out_mode) not in _Q_GATHER_WARMED:
        return None

    allow_chunk = (
        mode == "q"
        and m > DCP_Q_GATHER_MAX_ROWS
        and _env_on("SGLANG_ROCM_K31_DCP_Q_GATHER_CHUNK", "0")
    )
    if m > DCP_Q_GATHER_MAX_ROWS and not allow_chunk:
        return None

    from sglang.kernels.ops.kimi_k3_flydsl.attention.dcp8_q_bproj_wuk_gather_h96_kv512 import (
        q_b_allgather_wuk_all_heads,
        q_b_wuk_allgather_latent,
    )

    if mode == "latent":
        q_all = q_b_wuk_allgather_latent(comm, q_a, packed_w_qb, packed_w_uk)
        return q_all[..., :MLA_KV_LORA_RANK], q_all[..., MLA_KV_LORA_RANK:]

    if return_bf16:
        if out is None:
            out = q_a.new_empty((m, MLA_NUM_HEADS, MLA_KV_LORA_RANK + MLA_QK_ROPE_DIM))
        elif (
            out.shape != (m, MLA_NUM_HEADS, MLA_KV_LORA_RANK + MLA_QK_ROPE_DIM)
            or out.dtype != torch.bfloat16
            or not out.is_contiguous()
        ):
            return None
    else:
        out = None

    if return_q8:
        if out_q8 is None:
            out_q8 = torch.empty(
                (m, MLA_NUM_HEADS, Q8_RECORD_BYTES),
                dtype=torch.uint8,
                device=q_a.device,
            )
        elif (
            out_q8.shape != (m, MLA_NUM_HEADS, Q8_RECORD_BYTES)
            or out_q8.dtype != torch.uint8
            or not out_q8.is_contiguous()
        ):
            return None
    else:
        out_q8 = None

    if m <= DCP_Q_GATHER_MAX_ROWS:
        q_b_allgather_wuk_all_heads(
            comm, q_a, packed_w_qb, packed_w_uk, out=out, out_q8=out_q8
        )
    else:
        step = DCP_Q_GATHER_MAX_ROWS
        for s in range(0, m, step):
            e = min(s + step, m)
            q_b_allgather_wuk_all_heads(
                comm,
                q_a[s:e],
                packed_w_qb,
                packed_w_uk,
                out=None if out is None else out[s:e],
                out_q8=None if out_q8 is None else out_q8[s:e],
            )

    if return_bf16 and return_q8:
        return out[..., :MLA_KV_LORA_RANK], out[..., MLA_KV_LORA_RANK:], out_q8
    if return_bf16:
        return out[..., :MLA_KV_LORA_RANK], out[..., MLA_KV_LORA_RANK:]
    return out_q8


# ---------------------------------------------------------------------------
# 3. DSA Prologue: Fused q_a / kv_a RMSNorm + 656B fp8_ds_mla KV Insert
#    (`kimi_k3_flydsl.attention.dsa_prologue_qkv_a_norm_kv_insert_h7168`)
# ---------------------------------------------------------------------------


def _as_paged_fp8_ds_mla_view(
    kv_cache: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """Zero-copy view of SGLang's `DSATokenToKVPool.kv_buffer[layer]` into
    `uint8 [pages, 64, 656]` with `stride(0) % 16 == 0`, or None if incompatible."""
    if kv_cache is None or kv_cache.element_size() != 1:
        return None
    raw = kv_cache.view(torch.uint8)
    if (
        raw.ndim == 3
        and raw.shape[1] == FP8_DS_MLA_PAGE_SIZE
        and raw.shape[2] == FP8_DS_MLA_RECORD_BYTES
        and raw.stride(2) == 1
        and raw.stride(1) == FP8_DS_MLA_RECORD_BYTES
        and raw.stride(0) % 16 == 0
    ):
        return raw
    # SGLang DSATokenToKVPool allocates `[size + page_size, 1, 656]` contiguous.
    if (
        raw.ndim == 3
        and raw.shape[1] == 1
        and raw.shape[2] == FP8_DS_MLA_RECORD_BYTES
        and raw.is_contiguous()
        and raw.shape[0] % FP8_DS_MLA_PAGE_SIZE == 0
    ):
        pages = raw.shape[0] // FP8_DS_MLA_PAGE_SIZE
        return raw.view(pages, FP8_DS_MLA_PAGE_SIZE, FP8_DS_MLA_RECORD_BYTES)
    if (
        raw.ndim == 2
        and raw.shape[1] == FP8_DS_MLA_RECORD_BYTES
        and raw.is_contiguous()
        and raw.shape[0] % FP8_DS_MLA_PAGE_SIZE == 0
    ):
        pages = raw.shape[0] // FP8_DS_MLA_PAGE_SIZE
        return raw.view(pages, FP8_DS_MLA_PAGE_SIZE, FP8_DS_MLA_RECORD_BYTES)
    return None


def warmup_qkv_a_norm_kv_insert(
    device: torch.device,
    *,
    with_kv_insert: bool = True,
    with_norm_only: bool = True,
) -> bool:
    """Pre-compile `qkv_a_norm_kv_insert` variants outside HIP-graph capture."""
    if (
        not _env_on("SGLANG_ROCM_K31_DSA_QKV_NORM_INSERT")
        or not k31_dcp_mla_available()
        or _is_capturing()
    ):
        return False
    idx = _dev_idx(device)
    need_insert = with_kv_insert and f"qkv_norm_insert:1:{idx}" not in _WARMED
    need_norm = with_norm_only and f"qkv_norm_insert:0:{idx}" not in _WARMED
    if not need_insert and not need_norm:
        return True
    try:
        from sglang.kernels.ops.kimi_k3_flydsl.attention.dsa_prologue_qkv_a_norm_kv_insert_h7168.qkv_a_norm_kv_insert import (
            qkv_a_norm_kv_insert,
        )

        x = torch.zeros((1, MLA_QKV_A_MIN_COLS), dtype=torch.bfloat16, device=device)
        qw = torch.ones((MLA_Q_LORA_RANK,), dtype=torch.bfloat16, device=device)
        kvw = torch.ones((MLA_KV_LORA_RANK,), dtype=torch.bfloat16, device=device)
        q_out = torch.empty((1, MLA_Q_LORA_RANK), dtype=torch.bfloat16, device=device)
        kv_out = torch.empty((1, MLA_KV_LORA_RANK), dtype=torch.bfloat16, device=device)
        if need_norm:
            qkv_a_norm_kv_insert(x, qw, kvw, 1e-6, q_out, kv_out)
            _WARMED.add(f"qkv_norm_insert:0:{idx}")
        if need_insert:
            kv_cache = torch.zeros(
                (1, FP8_DS_MLA_PAGE_SIZE, FP8_DS_MLA_RECORD_BYTES),
                dtype=torch.uint8,
                device=device,
            )
            slots = torch.full((1,), -1, dtype=torch.int64, device=device)
            qkv_a_norm_kv_insert(
                x, qw, kvw, 1e-6, q_out, kv_out, kv_cache=kv_cache, slot_mapping=slots
            )
            _WARMED.add(f"qkv_norm_insert:1:{idx}")
        return True
    except Exception as e:
        logger.warning("k31_flydsl qkv_a_norm_kv_insert warmup failed: %s", e)
        return False


def k31_flydsl_qkv_a_norm_kv_insert(
    qkv_a: torch.Tensor,
    q_norm_weight: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    eps: float,
    *,
    kv_cache: Optional[torch.Tensor] = None,
    slot_mapping: Optional[torch.Tensor] = None,
    q_out: Optional[torch.Tensor] = None,
    kv_out: Optional[torch.Tensor] = None,
    index_side: Optional[Any] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused q_a/kv_a RMSNorm + 656B `fp8_ds_mla` KV-cache insert (NoPE, no MAX_M cap).

    Args:
        qkv_a: `[n, >=2112]` bf16 row `[q 1536 | kv 512 | k_pe 64 | ...]`, `stride(1)==1`,
            `stride(0) % 8 == 0` (accepts both `[n, 2112]` and slices of SGLang's
            merged projection front `[n, 3808]`).
        q_norm_weight: `[1536]` bf16 contiguous.
        kv_norm_weight: `[512]` bf16 contiguous.
        eps: Shared RMSNorm epsilon (`q_a_layernorm.variance_epsilon == kv_a_layernorm.variance_epsilon`).
        kv_cache: Optional SGLang `DSATokenToKVPool.kv_buffer[layer]` (`[slots, 1, 656]`
            or `[pages, 64, 656]` fp8/uint8). Writes power-of-two fp32 tile scales
            + e4m3fn codes + bf16 k_pe.
        slot_mapping: Optional DCP-localized `int64 [<= n]` contiguous slot indices
            (`< 0` skips non-owned tokens; e.g. `dsa_indexer_hip.dcp_local_store_loc`).
        q_out / kv_out: Optional preallocated bf16 output buffers.
        index_side: Optional `IndexSide` (requires merged `[pages, 64, 68]` indexer
            cache and `[qkv | wk | wv]` column layout).

    Returns:
        `(q_out, kv_out)` bf16 (`[n, 1536]`, `[n, 512]`), or `None` to fall back.
    """
    if (
        not _env_on("SGLANG_ROCM_K31_DSA_QKV_NORM_INSERT")
        or not k31_dcp_mla_available()
    ):
        return None
    if (
        qkv_a.ndim != 2
        or qkv_a.dtype != torch.bfloat16
        or qkv_a.stride(1) != 1
        or qkv_a.stride(0) % 8 != 0
        or qkv_a.shape[1]
        < (MLA_QKV_A_MIN_COLS + (160 if index_side is not None else 0))
    ):
        return None
    if (
        q_norm_weight.dtype != torch.bfloat16
        or not q_norm_weight.is_contiguous()
        or q_norm_weight.numel() != MLA_Q_LORA_RANK
        or kv_norm_weight.dtype != torch.bfloat16
        or not kv_norm_weight.is_contiguous()
        or kv_norm_weight.numel() != MLA_KV_LORA_RANK
    ):
        return None

    insert = kv_cache is not None and slot_mapping is not None
    paged_kv = None
    if insert:
        paged_kv = _as_paged_fp8_ds_mla_view(kv_cache)
        if (
            paged_kv is None
            or slot_mapping.dtype != torch.int64
            or not slot_mapping.is_contiguous()
        ):
            return None

    dev = qkv_a.device
    idx = _dev_idx(dev)
    warm_key = f"qkv_norm_insert:{int(insert)}:{idx}"
    if index_side is None and warm_key not in _WARMED:
        if not warmup_qkv_a_norm_kv_insert(
            dev, with_kv_insert=insert, with_norm_only=not insert
        ):
            return None
    elif index_side is not None and _is_capturing():
        return None

    n = qkv_a.shape[0]
    if q_out is None:
        q_out = torch.empty((n, MLA_Q_LORA_RANK), dtype=torch.bfloat16, device=dev)
    elif (
        q_out.shape != (n, MLA_Q_LORA_RANK)
        or q_out.dtype != torch.bfloat16
        or not q_out.is_contiguous()
    ):
        return None
    if kv_out is None:
        kv_out = torch.empty((n, MLA_KV_LORA_RANK), dtype=torch.bfloat16, device=dev)
    elif (
        kv_out.shape != (n, MLA_KV_LORA_RANK)
        or kv_out.dtype != torch.bfloat16
        or not kv_out.is_contiguous()
    ):
        return None

    if n == 0:
        return q_out, kv_out

    from sglang.kernels.ops.kimi_k3_flydsl.attention.dsa_prologue_qkv_a_norm_kv_insert_h7168.qkv_a_norm_kv_insert import (
        qkv_a_norm_kv_insert,
    )

    qkv_a_norm_kv_insert(
        qkv_a,
        q_norm_weight,
        kv_norm_weight,
        float(eps),
        q_out,
        kv_out,
        kv_cache=paged_kv,
        slot_mapping=slot_mapping if insert else None,
        index=index_side,
    )
    return q_out, kv_out


# ---------------------------------------------------------------------------
# 4. MXFP4 Paged Indexer Scorer + Local Top-2048
#    (`kimi_k3_flydsl.indexer.mxfp4_paged_score_topk_d128_h32_top2048`)
#
#    NOTE: Requires merged `[pages, 64, 68]` uint8 index pages (stride >= 4352),
#    `rows <= 256`, `max_query_len <= 6`, `width <= 131072`. Opt-in (`default=0`)
#    until SGLang's `Fp4IndexKeyCache` uses a merged buffer or the kernel takes
#    independent payload/scale strides.
# ---------------------------------------------------------------------------


def set_fp4_paged_score_topk_scratch_rows(rows: int) -> bool:
    """Size per-stream scratch planes for `mxfp4_paged_score_topk` (0.59 MB/row + 0.5 MB)."""
    if not k31_dcp_mla_available() or not (1 <= rows <= FP4_PAGED_SCORE_TOPK_MAX_ROWS):
        return False
    from sglang.kernels.ops.kimi_k3_flydsl.indexer.mxfp4_paged_score_topk_d128_h32_top2048.host import (
        set_scratch_rows,
    )

    set_scratch_rows(rows)
    return True


def warmup_fp4_paged_score_topk(
    device: torch.device,
    *,
    scratch_rows: int = FP4_PAGED_SCORE_TOPK_MAX_ROWS,
) -> bool:
    """Pre-compile all chunk/merge variants and allocate stream scratch outside capture."""
    if (
        not _env_on("SGLANG_ROCM_K31_FP4_PAGED_SCORE_TOPK", "0")
        or not k31_dcp_mla_available()
        or _is_capturing()
    ):
        return False
    idx = _dev_idx(device)
    key = f"fp4_paged_score_topk:{idx}"
    if key in _WARMED:
        return True
    try:
        from sglang.kernels.ops.kimi_k3_flydsl.indexer.mxfp4_paged_score_topk_d128_h32_top2048 import (
            mxfp4_paged_score_topk,
        )
        from sglang.kernels.ops.kimi_k3_flydsl.indexer.mxfp4_paged_score_topk_d128_h32_top2048.host import (
            set_scratch_rows,
        )

        set_scratch_rows(min(max(1, scratch_rows), FP4_PAGED_SCORE_TOPK_MAX_ROWS))
        z = lambda *shape, dtype: torch.zeros(*shape, dtype=dtype, device=device)  # noqa: E731
        cache = z(1, INDEXER_PAGE_SIZE, 68, dtype=torch.uint8)
        out_idx = z(1, INDEXER_TOPK, dtype=torch.int32)
        out_sc = z(1, INDEXER_TOPK, dtype=torch.float32)
        mxfp4_paged_score_topk(
            z(1, INDEXER_HEADS, 64, dtype=torch.uint8),
            z(1, 1, 4, 16, 4, dtype=torch.uint8),
            z(1, INDEXER_HEADS, dtype=torch.float32),
            cache,
            z(1, 1, dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32, device=device),
            z(1, dtype=torch.int32),
            1,
            out_idx,
            out_sc,
            uniform=True,
        )
        _WARMED.add(key)
        return True
    except Exception as e:
        logger.warning("k31_flydsl fp4_paged_score_topk warmup failed: %s", e)
        return False


def local_indices_to_dcp_global_positions(
    local_indices: torch.Tensor,
    world: int = DCP8_WORLD,
    rank: int = 0,
) -> torch.Tensor:
    """Map rank-local key indices `[rows, 2048]` (`-1` padded) to DCP global
    positions (`idx * world + rank` where `idx >= 0`, else `-1`) for
    `dcp_global_slots_hip`."""
    return torch.where(
        local_indices >= 0, local_indices * int(world) + int(rank), local_indices
    )


def k31_flydsl_fp4_paged_score_topk(
    q_payload: torch.Tensor,
    q_scales: torch.Tensor,
    weights: torch.Tensor,
    merged_index_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    row_ends: torch.Tensor,
    max_query_len: int,
    *,
    uniform: bool = True,
    out_indices: Optional[torch.Tensor] = None,
    out_scores: Optional[torch.Tensor] = None,
    force_fused: bool = False,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused MXFP4 paged indexer scoring + per-row local top-2048 (one launch).

    Replaces `fp4_paged_mqa_logits` + `dcp_local_candidates_hip` (logits never
    hit HBM) when a merged `[pages, 64, 68]` uint8 index cache is available and
    `1 <= max_query_len <= 6`, `1 <= rows <= 256`, `width <= 131072`.

    Returns:
        `(out_indices [rows, 2048] int32, out_scores [rows, 2048] fp32)` or `None`
        to fall back to SGLang's split scorer + top-k.
    """
    if (
        not _env_on("SGLANG_ROCM_K31_FP4_PAGED_SCORE_TOPK", "0")
        or not k31_dcp_mla_available()
    ):
        return None
    if (
        q_payload.ndim != 3
        or q_payload.dtype != torch.uint8
        or q_payload.shape[1:] != (INDEXER_HEADS, 64)
        or not q_payload.is_contiguous()
        or q_scales.dtype != torch.uint8
        or not q_scales.is_contiguous()
    ):
        return None
    rows = q_payload.shape[0]
    batch = query_start_loc.numel() - 1
    if (
        not (1 <= rows <= FP4_PAGED_SCORE_TOPK_MAX_ROWS)
        or batch < 1
        or not (1 <= max_query_len <= FP4_PAGED_SCORE_TOPK_MAX_QLEN)
    ):
        return None
    if (
        weights.dtype != torch.float32
        or weights.shape != (rows, INDEXER_HEADS)
        or not weights.is_contiguous()
        or block_table.dtype != torch.int32
        or block_table.ndim != 2
        or block_table.stride(1) != 1
        or block_table.shape[0] < batch
        or query_start_loc.dtype != torch.int32
        or row_ends.dtype != torch.int32
        or row_ends.shape != (rows,)
    ):
        return None
    if (
        merged_index_cache.dtype != torch.uint8
        or merged_index_cache.ndim != 3
        or merged_index_cache.shape[1:] != (INDEXER_PAGE_SIZE, 68)
        or merged_index_cache.stride(2) != 1
        or merged_index_cache.stride(1) != 68
        or merged_index_cache.stride(0) < INDEXER_MERGED_PAGE_BYTES
    ):
        return None

    width = block_table.shape[1] * INDEXER_PAGE_SIZE
    if width == 0 or width > FP4_PAGED_SCORE_TOPK_MAX_WIDTH:
        return None

    from sglang.kernels.ops.kimi_k3_flydsl.indexer.mxfp4_paged_score_topk_d128_h32_top2048 import (
        mxfp4_paged_score_topk,
        prefer_fused,
    )

    if not force_fused and not prefer_fused(batch, width):
        return None

    dev = q_payload.device
    if f"fp4_paged_score_topk:{_dev_idx(dev)}" not in _WARMED:
        if not warmup_fp4_paged_score_topk(dev):
            return None

    if out_indices is None:
        out_indices = torch.empty((rows, INDEXER_TOPK), dtype=torch.int32, device=dev)
    if out_scores is None:
        out_scores = torch.empty((rows, INDEXER_TOPK), dtype=torch.float32, device=dev)

    mxfp4_paged_score_topk(
        q_payload,
        q_scales,
        weights,
        merged_index_cache,
        block_table,
        query_start_loc,
        row_ends,
        int(max_query_len),
        out_indices,
        out_scores,
        uniform=bool(uniform),
    )
    return out_indices, out_scores


# ---------------------------------------------------------------------------
# 5. MXFP4 Prefill Indexer Top-2048 Select
#    (`kimi_k3_flydsl.indexer.mxfp4_prefill_topk_d128_h32_top2048`)
# ---------------------------------------------------------------------------


@triton.jit
def _add_ragged_offset_inplace_kernel(
    out_ptr,
    offset_ptr,
    stride_out,
    rows,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0)
    if r >= rows:
        return
    off_val = tl.load(offset_ptr + r)
    if off_val == 0:
        return
    base = out_ptr + r.to(tl.int64) * stride_out
    for start in range(0, TOPK, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < TOPK
        v = tl.load(base + cols, mask=mask, other=-1)
        v = tl.where(v >= 0, v + off_val, v)
        tl.store(base + cols, v, mask=mask)


def warmup_fp4_prefill_topk(device: torch.device) -> bool:
    """Pre-compile the 4 FlyDSL prefill top-k kernels + offset epilogue outside capture."""
    if (
        not _env_on("SGLANG_ROCM_K31_FP4_PREFILL_TOPK")
        or not k31_dcp_mla_available()
        or _is_capturing()
    ):
        return False
    idx = _dev_idx(device)
    key = f"fp4_prefill_topk:{idx}"
    if key in _WARMED:
        return True
    try:
        from sglang.kernels.ops.kimi_k3_flydsl.indexer.mxfp4_prefill_topk_d128_h32_top2048 import (
            available,
            topk_rows,
        )

        if not available():
            return False
        logits = torch.zeros((1, 4096), dtype=torch.float32, device=device)
        ks = torch.zeros((1,), dtype=torch.int32, device=device)
        ke = torch.full((1,), 4096, dtype=torch.int32, device=device)
        out = torch.empty((1, INDEXER_TOPK), dtype=torch.int32, device=device)
        topk_rows(logits, ks, ke, out)
        # Warm the ragged offset kernel too.
        offs = torch.zeros((1,), dtype=torch.int32, device=device)
        _add_ragged_offset_inplace_kernel[(1,)](
            out, offs, out.stride(0), 1, TOPK=INDEXER_TOPK, BLOCK=512
        )
        _WARMED.add(key)
        return True
    except Exception as e:
        logger.warning("k31_flydsl fp4_prefill_topk warmup failed: %s", e)
        return False


def k31_flydsl_fp4_prefill_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    *,
    row_starts: Optional[torch.Tensor] = None,
    ke: Optional[torch.Tensor] = None,
    topk_indices_offset: Optional[torch.Tensor] = None,
    order: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    min_width: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """Exact prefill top-2048 over fp32 logits `[rows, width]` on window `[ks, ke)`.

    Length-gated by `min_width` (env `SGLANG_ROCM_K31_FP4_PREFILL_TOPK_MIN_WIDTH`,
    default 65536) because the 4-launch chain (~40 us fixed overhead) loses to
    single-launch `coop_topk`/`topk_v2` below ~60K mean window (e.g. 34K prefill)
    and wins 1.2x-1.7x above ~65K (e.g. 128K high chunks).

    When `topk_indices_offset` is provided (SGLang RAGGED convention:
    `out = window_rel_pos + topk_indices_offset[row]` for valid entries, `-1` padded),
    applies a fused in-place offset epilogue.
    """
    if (
        not _env_on("SGLANG_ROCM_K31_FP4_PREFILL_TOPK")
        or not k31_dcp_mla_available()
        or topk != INDEXER_TOPK
        or logits.ndim != 2
        or logits.dtype != torch.float32
        or logits.stride(1) != 1
        or logits.stride(0) % 4 != 0
        or logits.data_ptr() % 16 != 0
    ):
        return None
    rows, width = logits.shape
    if rows == 0:
        return (
            out
            if out is not None
            else torch.empty((0, INDEXER_TOPK), dtype=torch.int32, device=logits.device)
        )
    gate_width = (
        min_width
        if min_width is not None
        else _env_int("SGLANG_ROCM_K31_FP4_PREFILL_TOPK_MIN_WIDTH", 65536)
    )
    if width < gate_width:
        return None

    dev = logits.device
    if f"fp4_prefill_topk:{_dev_idx(dev)}" not in _WARMED:
        if not warmup_fp4_prefill_topk(dev):
            return None

    if row_starts is None:
        ks = torch.zeros((rows,), dtype=torch.int32, device=dev)
    else:
        ks = row_starts.to(dtype=torch.int32).contiguous()
        if ks.shape != (rows,):
            return None

    if ke is None:
        lens_i32 = lengths.to(dtype=torch.int32).contiguous()
        if lens_i32.shape != (rows,):
            return None
        ke_t = ks + lens_i32
    else:
        ke_t = ke.to(dtype=torch.int32).contiguous()
        if ke_t.shape != (rows,):
            return None

    if out is None:
        out = torch.empty((rows, INDEXER_TOPK), dtype=torch.int32, device=dev)
    elif (
        out.shape != (rows, INDEXER_TOPK)
        or out.dtype != torch.int32
        or out.stride(1) != 1
    ):
        return None

    from sglang.kernels.ops.kimi_k3_flydsl.indexer.mxfp4_prefill_topk_d128_h32_top2048 import (
        topk_rows,
    )

    topk_rows(logits, ks, ke_t, out, order=order)

    if topk_indices_offset is not None:
        offs = topk_indices_offset.to(dtype=torch.int32).contiguous()
        if offs.shape != (rows,):
            return None
        _add_ragged_offset_inplace_kernel[(rows,)](
            out, offs, out.stride(0), rows, TOPK=INDEXER_TOPK, BLOCK=512
        )
    return out


# ---------------------------------------------------------------------------
# Unified warmup entrypoint (call once before HIP-graph capture)
# ---------------------------------------------------------------------------


def warmup_all_k31_dcp_mla_flydsl(
    device: torch.device,
    *,
    dcp_group=None,
    is_lse_base_on_e: bool = True,
    warm_q_gather_q8: bool = False,
) -> dict[str, bool]:
    """Initialize and warm up all enabled DCP8 MLA + DSA Indexer in-tree FlyDSL ops.

    Must be called collectively across all ranks of `dcp_group` BEFORE HIP-graph capture.
    """
    results: dict[str, bool] = {
        "dcp_vup_combine": False,
        "dcp_q_gather": False,
        "qkv_a_norm_kv_insert": False,
        "fp4_prefill_topk": False,
    }
    if not k31_dcp_mla_available() or _is_capturing():
        return results

    if dcp_group is not None:
        results["dcp_vup_combine"] = init_dcp_vup_combine(
            dcp_group,
            device=device,
            is_lse_base_on_e=is_lse_base_on_e,
            warm_ungated=True,
            warm_gated=True,
        )
        results["dcp_q_gather"] = init_dcp_q_gather(
            dcp_group,
            device=device,
            mode="q",
            warm_bf16=True,
            warm_q8=warm_q_gather_q8,
            warm_both=warm_q_gather_q8,
        )
    results["qkv_a_norm_kv_insert"] = warmup_qkv_a_norm_kv_insert(
        device, with_kv_insert=True, with_norm_only=True
    )
    results["fp4_prefill_topk"] = warmup_fp4_prefill_topk(device)
    return results
