"""Kimi-K3.1 gfx950 DSA verify front fusion behind SGLANG_OPT_K3_DSA_FUSED_FRONT
(default off), after TokenSpeed #3755. Applies to target-verify forwards of a DSA layer
whose projection front ran in the monokernel (``_mono_pre``), without DCP.

The index key LayerNorm + FP8 index-K store, the index query quant + head gate and the
fp8_ds_mla latent KV store run in one launch (``dsa_fused_front``), instead of
``_index_k_norm_store`` + ``_indexer_q_quant_head_gate`` before the top-k and
``_quantize_k_cache_fast`` + ``set_mla_kv_buffer`` after it. The latent store moves
ahead of the indexer: the layer's forward arms a ``FrontKv`` on the indexer's NoPE
prologue (``arm_front_from_mono_pre``; not ``forward_absorb_rocm_prepare``, whose
``_mono_pre`` branch keeps the source shape the monokernel plugin checks), which
records the pool's own write (``capture_kv_write``) and launches it with the indexer
prologue; the core then attends with ``save_kv_cache=False`` (``front_kv_stored``).

Every decision depends on module setup and shapes only, so a captured graph and its
replays agree, and every decline leaves the stock path to run.
"""

from __future__ import annotations

import contextlib
import functools
from typing import Optional

from sglang.srt.environ import envs
from sglang.srt.utils import is_gfx95_supported, print_info_once

_is_gfx95 = is_gfx95_supported()


@functools.lru_cache(maxsize=1)
def front_enabled() -> bool:
    return _is_gfx95 and envs.SGLANG_OPT_K3_DSA_FUSED_FRONT.get()


def _verify_no_dcp(attn, forward_batch, backend_known: bool = True) -> bool:
    return (
        forward_batch.forward_mode.is_target_verify()
        and attn.dcp_size == 1
        and attn.use_dsa
        # not yet dispatched when the layer's forward arms: index_kv_prep checks it
        and (not backend_known or attn.current_attention_backend == "dsa")
        # NoPE: the core attends through its plain absorbed attn_mqa call
        and attn.rotary_emb is None
        and "_mono_pre" in vars(attn)
    )


# ---- front: the latent KV store recorded at the pool, launched with the indexer prologue


class FrontKv:
    """The latent rows a layer's verify forward stores, handed from prepare to the
    indexer prologue; ``stored`` once the KV write has been issued."""

    def __init__(self, attn_mqa, forward_batch, k_nope, k_pe) -> None:
        self.attn_mqa = attn_mqa
        self.forward_batch = forward_batch
        self.k_nope = k_nope
        self.k_pe = k_pe
        self.stored = False
        # set when armed ahead of the backend dispatch: index_kv_prep checks its backend
        self.attn = None


# the records of an open capture_latent_store, else None
_kv_capture: Optional[list] = None


def capture_kv_write(pool, dst_buffer, loc, cache_k_nope, cache_k_rope) -> bool:
    """Inside ``_capture_latent_store``: record the pool's fp8_ds_mla write instead of
    launching it. False outside one, or for a write the fused front does not take (the
    pool then writes it itself)."""
    from sglang.kernels.ops.attention.dsa.dsa_fused_front import KvRowsStore
    from sglang.srt.layers.attention.dsa import dsa_prologue_hip

    if _kv_capture is None or _kv_capture:
        return False
    plan = dsa_prologue_hip.fp8_ds_mla_store_plan(
        pool, dst_buffer, loc, cache_k_nope, cache_k_rope
    )
    if plan is None:
        return False
    _kv_capture.append(KvRowsStore(**plan))
    return True


@contextlib.contextmanager
def _capturing():
    global _kv_capture
    records: list = []
    _kv_capture = records
    try:
        yield records
    finally:
        _kv_capture = None


def _capture_latent_store(front: FrontKv):
    """The stock latent store of ``front``, recorded (a KvRowsStore) or, when the pool
    declined the record, already issued (None)."""
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc
    from sglang.srt.model_executor.forward_context import get_kv_layers

    layer = front.attn_mqa
    with _capturing() as records:
        get_kv_layers().layer(layer.layer_id).store_mla(
            layer,
            KVWriteLoc.for_layer(front.forward_batch, layer),
            front.k_nope,
            front.k_pe,
        )
    return records[0] if records else None


def arm_front(attn, forward_batch, latent_cache, k_nope) -> Optional[FrontKv]:
    """Before the indexer of a monokernel verify forward: hand it the latent rows to
    store. k_nope [T, 1, R] and latent_cache [T, R + rope] as prepare holds them."""
    return _arm_front(attn, forward_batch, latent_cache, k_nope, backend_known=True)


def arm_front_from_mono_pre(attn, forward_batch) -> Optional[FrontKv]:
    """arm_front at the top of a layer forward, before the attention backend of this
    batch is dispatched, with the latent rows of the monokernel plugin's projection
    front as forward_absorb_rocm_prepare reads them from ``_mono_pre``. The core finds
    the armed front on the layer (front_kv_stored); disarm_front drops it."""
    if not front_enabled():
        return None
    pre = vars(attn).get("_mono_pre")
    if (
        pre is None
        or attn.q_lora_rank is None
        or "latent" not in pre
        or "k_nope" not in pre
    ):
        return None
    front = _arm_front(
        attn,
        forward_batch,
        pre["latent"],
        pre["k_nope"].unsqueeze(1),
        backend_known=False,
    )
    if front is not None:
        front.attn = attn
        vars(attn)["_dsa_front_kv"] = front
    return front


def front_kv_stored(attn) -> bool:
    """In the core: whether this layer forward's armed front stored the latent KV."""
    front = vars(attn).get("_dsa_front_kv")
    return front is not None and front.stored


def _arm_front(
    attn, forward_batch, latent_cache, k_nope, backend_known: bool
) -> Optional[FrontKv]:
    if not front_enabled() or not _verify_no_dcp(attn, forward_batch, backend_known):
        return None
    indexer = attn.indexer
    prologue = None if indexer is None else indexer.rocm_nope_prologue
    if prologue is None or indexer.fp4_index_k:
        return None
    k_pe = latent_cache[..., attn.kv_lora_rank :].unsqueeze(1)
    front = FrontKv(attn.attn_mqa, forward_batch, k_nope, k_pe)
    prologue.front_kv = front
    return front


def disarm_front(attn, front: Optional[FrontKv]) -> bool:
    """After the indexer: whether the latent KV is already stored."""
    if front is None:
        return False
    attn.indexer.rocm_nope_prologue.front_kv = None
    vars(attn).pop("_dsa_front_kv", None)
    return front.stored


def index_kv_prep(indexer, forward_batch, layer_id: int, query, gate, key, front):
    """RocmNoPEPrologue.forward's (q_fp8, weights) with the index key and the latent KV
    stored in one launch; None leaves the indexer prologue to the stock path (the
    latent KV is stored either way)."""
    from sglang.kernels.ops.attention.dsa import dsa_fused_front, dsa_prologue_hip
    from sglang.srt.layers.attention.dsa import dsa_prologue_hip as glue

    if front.attn is not None and front.attn.current_attention_backend != "dsa":
        # armed before the dispatch: nothing written, the core stores the latent KV
        return None
    record = _capture_latent_store(front)
    front.stored = True
    if record is None:
        return None
    plan = glue.index_qk_prep_plan(indexer, forward_batch, layer_id, query, gate, key)
    if plan is None or plan[0]:
        # no fused index prep (fp4 is refused at arm time): the KV store alone
        dsa_prologue_hip.fp8_ds_mla_store(
            record.kv_buffer,
            record.loc,
            record.k_nope,
            record.k_rope,
            scale_ue8m0=record.scale_ue8m0,
            dcp_size=record.dcp_size,
            dcp_rank=record.dcp_rank,
        )
        return None
    print_info_once("DSA fused front: index prep + latent KV store in one launch")
    return dsa_fused_front.dsa_front_fp8(kv=record, **plan[1])
