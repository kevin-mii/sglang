"""ROCm draft attention with BF16 dots and rank-local DCP sliding windows."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.attention.mla_window_indices import mla_window_sparse_indices
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils import is_gfx95_supported

if TYPE_CHECKING:
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing


logger = logging.getLogger(__name__)


def init_draft_backend(backend: TritonAttnBackend, model_runner: ModelRunner) -> None:
    """Configure a ROCm draft worker's Triton backend once its DCP size is final."""
    from sglang.srt.speculative.dflash_utils import parse_dflash_draft_config

    algorithm = model_runner.spec_algorithm
    # DFLASH / DSPARK draft KV follows --kv-cache-dtype unless
    # --speculative-draft-kv-cache-dtype says otherwise; keep q and the attention
    # math in BF16 over it instead of casting q and the probabilities to FP8.
    backend.draft_bf16_dot = algorithm.is_dflash_family()
    # A DFLASH draft never runs forward_decode, so its graphs skip the split-KV
    # decode partials (all heads under DCP: ~14.5 GiB a rank for K3.1's MLA5 draft).
    backend.runs_decode = not algorithm.is_dflash()
    # The monokernel's DFLASH MLA draft verifies on its own tuning of the
    # grouped-head kernel (a sliding window, two heads a tile); nothing else does.
    if (
        algorithm.is_dflash()
        and backend.use_mla
        and backend.topk == 1
        and is_gfx95_supported()
        and get_exec().kernel.enable_amd_monokernel
        and parse_dflash_draft_config(
            draft_hf_config=model_runner.model_config.hf_config
        ).is_mla
    ):
        from sglang.kernels.ops.attention.verify_mla_draft import verify_mla_draft_fwd

        backend.verify_mla_draft_fwd = torch.compiler.disable(verify_mla_draft_fwd)
    if algorithm.is_dflash() and backend.use_mla and backend.dcp_size > 1:
        backend.mla_dcp_window_verify = MlaDcpWindowVerify(backend)
        # Each layer applies its own window there, so the backend builds no
        # window rail.
        backend.sliding_window_size = None


def check_dcp_mla_draft(draft_hf_config) -> None:
    """Refuse the DFLASH MLA drafts this backend cannot serve under DCP; a compact
    draft window is settled later, as for the MLA-only backends."""
    from sglang.srt.speculative.dflash_utils import (
        get_dflash_layer_types,
        parse_dflash_draft_config,
    )

    if not parse_dflash_draft_config(draft_hf_config=draft_hf_config).is_mla:
        return
    # Only the ROCm MLA forward (SGLANG_USE_AITER) hands this backend a DCP verify
    # window with gathered heads and merges its rank-local partials.
    if not envs.SGLANG_USE_AITER.get():
        raise ValueError(
            "On ROCm, DFLASH mla drafts run on the triton draft attention backend "
            "under --dcp-size > 1 only with SGLANG_USE_AITER=1; otherwise serve "
            "them without DCP."
        )
    layer_types = get_dflash_layer_types(draft_hf_config)
    if not layer_types or any(t != "sliding_attention" for t in layer_types):
        raise ValueError(
            "The triton draft attention backend serves only sliding_attention "
            f"DFLASH mla drafts under --dcp-size > 1 (layer_types={layer_types}); "
            "serve full-attention drafts without DCP."
        )


class MlaDcpWindowVerify:
    """Attend to this rank's keys in [p - window, p] and return partials for DCP.

    Read window rows from req_to_token or the draft ring, without a global prefix rail.
    """

    def __init__(self, backend: TritonAttnBackend):
        self.backend = backend
        # The DFLASH worker hands the ring over (set_draft_kv_ring) after the backends exist.
        self.draft_kv_ring: Optional[DFlashDraftKVRing] = None
        # Built at the first sliding layer of a forward and reused by the next ones:
        # (forward_batch, layer_id, window, indices, counts).
        self._index_cache = None

    def window_sparse_indices(
        self, layer: RadixAttention, forward_batch: ForwardBatch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reuse rank-local window indices across consecutive matching draft layers."""
        cache = self._index_cache
        if (
            cache is not None
            and cache[0] is forward_batch
            and cache[1] == layer.layer_id - 1
            and cache[2] == layer.sliding_window_size
        ):
            indices, counts = cache[3], cache[4]
        else:
            backend = self.backend
            ring = self.draft_kv_ring
            indices, counts = mla_window_sparse_indices(
                req_to_token=backend.req_to_token,
                req_pool_indices=forward_batch.req_pool_indices,
                positions=forward_batch.positions,
                window_left=layer.sliding_window_size,
                dcp_size=backend.dcp_size,
                dcp_rank=backend.dcp_rank,
                page_size=backend.page_size,
                v2p=None if ring else backend.runner_ids.full_v2p_table,
                ring_rows_per_req=ring.rows_per_req if ring else 0,
                min_pos=ring.min_pos if ring else None,
            )
        self._index_cache = (
            forward_batch,
            layer.layer_id,
            layer.sliding_window_size,
            indices,
            counts,
        )
        return indices, counts

    def forward(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        causal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rank-local (out, base-2 lse) of one layer; the window's own keys are
        read back from the cache, where the caller wrote them."""
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla import (
            triton_sparse_mla_fwd,
        )

        if not (causal and forward_batch.forward_mode.is_target_verify()):
            raise NotImplementedError(
                "DCP Triton extend applies a sliding window only to causal MLA "
                "target-verify forwards"
            )
        swa_verify = self.backend.draft_swa_verify
        if swa_verify is not None:
            partials = swa_verify.forward_window_partial(
                q, layer, forward_batch, self.draft_kv_ring
            )
            if partials is not None:
                return partials
        indices, _ = self.window_sparse_indices(layer, forward_batch)
        q = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        out, lse = triton_sparse_mla_fwd(
            q_nope=q[..., : layer.v_head_dim],
            q_rope=q[..., layer.v_head_dim :],
            kv=self.backend.token_to_kv_pool.get_key_buffer(layer.layer_id),
            indices=indices.unsqueeze(1),
            sm_scale=layer.scaling,
            d_v=layer.v_head_dim,
            return_lse=True,
            # A raw FP8 cache is upcast; q stays BF16.
            bf16_dot=True,
        )
        # The kernel's LSE is natural log and the merge of Triton partials is base 2
        # (is_mla_dcp_lse_base_on_e); -inf rows (no owned key) stay -inf.
        return out.squeeze(0).flatten(1), lse * math.log2(math.e)


class DraftSwaVerify:
    """A DFLASH draft's verify block on the split-KV sliding-window kernels of
    ``dflash_draft_swa_verify`` (SGLANG_ROCM_ENABLE_DFLASH_DRAFT_SWA_VERIFY).

    Each entry returns a falsy value for a block the kernels cannot serve, which
    then stays on the stock path; the reason is logged once.
    """

    def __init__(self, backend: TritonAttnBackend):
        self.backend = backend
        # 0 / unset: the kernel module's own launch plan
        self.n_splits = envs.SGLANG_ROCM_DFLASH_DRAFT_SWA_VERIFY_SPLITS.get() or None
        self.tile_heads = (
            envs.SGLANG_ROCM_DFLASH_DRAFT_SWA_VERIFY_TILE_HEADS.get() or None
        )
        self._logged_reasons = set()

    def _falls_back(self, path: str, reason: str) -> None:
        if (path, reason) not in self._logged_reasons:
            self._logged_reasons.add((path, reason))
            logger.info(
                "DFLASH draft SWA verify kernel skipped (%s): %s; using the stock "
                "Triton path",
                path,
                reason,
            )

    def forward_rail(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        o: torch.Tensor,
        layer: RadixAttention,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        sliding_window_size: int,
        *,
        causal: bool,
        sinks,
        logits_soft_cap,
        score_mod,
        aux_tensors,
        unit_scales: bool,
    ) -> bool:
        """Without DCP: the block over its prefix (window) rail. True if ``o`` was
        written."""
        from sglang.kernels.ops.attention import dflash_draft_swa_verify as dsv

        backend = self.backend
        metadata = backend.forward_metadata
        if aux_tensors is not None or metadata.custom_mask is not None:
            self._falls_back("rail", "aux tensors / custom mask")
            return False
        if not unit_scales:
            self._falls_back("rail", "scaled KV cache")
            return False
        q3 = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        k3 = k.view(-1, layer.tp_k_head_num, layer.qk_head_dim)
        v3 = v.view(-1, layer.tp_v_head_num, layer.v_head_dim)
        o3 = o.view(-1, layer.tp_q_head_num, layer.v_head_dim)
        kv = backend.kv_layers.read(layer.layer_id)
        k_buf, v_buf = kv.key(), kv.value()
        gate = dict(
            causal=causal,
            sinks=sinks,
            logit_cap=logits_soft_cap,
            xai_temperature_len=layer.xai_temperature_len,
            score_mod=score_mod,
        )
        rail = (
            q3,
            k3,
            v3,
            o3,
            k_buf,
            v_buf,
            metadata.qo_indptr,
            kv_indptr,
            kv_indices,
            metadata.max_extend_len,
            layer.scaling,
            sliding_window_size,
        )
        # upstream's GQA-packed kernel where it compiles (BF16 cache, a
        # power-of-two 16..128-row tile and head dim)
        if dsv.can_handle(
            q3, k3, v3, k_buf, v_buf, metadata.qo_indptr, metadata.max_extend_len,
            **gate,
        ):  # fmt: skip
            dsv.draft_swa_verify_fwd(*rail)
            return True
        reason = dsv.packed_unsupported_reason(
            q3, k3, v3, k_buf, v_buf, metadata.qo_indptr, metadata.max_extend_len,
            sliding_window_size=sliding_window_size, tile_heads=self.tile_heads,
            **gate,
        )  # fmt: skip
        if reason is not None:
            self._falls_back("rail", reason)
            return False
        dsv.draft_swa_packed_fwd(
            *rail, n_splits=self.n_splits, tile_heads=self.tile_heads
        )
        return True

    def forward_window_partial(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        ring: Optional[DFlashDraftKVRing],
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Under DCP: MlaDcpWindowVerify.forward's rank-local (out, base-2 lse),
        with the window rows addressed in the kernel (no index list)."""
        from sglang.kernels.ops.attention import dflash_draft_swa_verify as dsv

        backend = self.backend
        q3 = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        k_buf = backend.token_to_kv_pool.get_key_buffer(layer.layer_id)
        v_buf = k_buf[..., : layer.v_head_dim]
        num_reqs = forward_batch.req_pool_indices.shape[0]
        rows_per_req = q3.shape[0] // max(num_reqs, 1)
        if num_reqs == 0 or rows_per_req * num_reqs != q3.shape[0]:
            reason = "ragged block lengths"
        else:
            reason = dsv.window_partial_unsupported_reason(
                q3,
                k_buf,
                v_buf,
                rows_per_req,
                layer.sliding_window_size,
                dcp_size=backend.dcp_size,
                tile_heads=self.tile_heads,
            )
        if reason is not None:
            self._falls_back("dcp window", reason)
            return None
        out, lse = dsv.draft_swa_window_partial_fwd(
            q3,
            k_buf,
            v_buf,
            forward_batch.positions,
            forward_batch.req_pool_indices,
            rows_per_req=rows_per_req,
            window=layer.sliding_window_size,
            sm_scale=layer.scaling,
            dcp_size=backend.dcp_size,
            dcp_rank=backend.dcp_rank,
            req_to_token=backend.req_to_token,
            page_size=backend.page_size,
            v2p=None if ring else backend.runner_ids.full_v2p_table,
            ring_rows_per_req=ring.rows_per_req if ring else 0,
            min_pos=ring.min_pos if ring else None,
            n_splits=self.n_splits,
            tile_heads=self.tile_heads,
        )
        return out.flatten(1), lse
