"""The packed DFlash draft sliding-window verify kernels on the K3.1 draft's shape
(absorbed MLA: 576 = 512 + 64 qk dim, Dv 512, one shared FP8 KV head; 12 heads a
TP8 rank, 96 under DCP8), compiled for the device, against the paths they replace:

* without DCP: ``extend_attention_fwd`` (BF16 dots), ``verify_mla_draft_fwd`` (the
  monokernel's draft verify) and an fp32 torch reference, over the window rail;
* under DCP: ``triton_sparse_mla_fwd`` over ``mla_window_sparse_indices``'s lists
  (MlaDcpWindowVerify's stock path) and an fp32 torch reference.

Every tile width and split count must agree: a tile shape that miscomputes on the
device shows up here, not in the CPU interpreter test
(test/registered/unit/kernels/test_dflash_draft_swa_packed.py)."""

import math
import unittest

import torch

from sglang.kernels.ops.attention import dflash_draft_swa_verify as dsv
from sglang.kernels.ops.attention.dsa.triton_sparse_mla import triton_sparse_mla_fwd
from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.kernels.ops.attention.mla_window_indices import mla_window_sparse_indices
from sglang.kernels.ops.attention.verify_mla_draft import verify_mla_draft_fwd
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=240, suite="base-b-test-1-gpu-small-amd-mi35x")

DEVICE = "cuda"
FP8 = torch.float8_e4m3fn
D, DV = 576, 512
SM_SCALE = 192**-0.5
# BF16 probabilities and outputs on both sides (|out| <= 8: half-ulp 2^-6)
TOL = 5e-2
TILE_HEADS = (None, 2, 4, 8)
SPLITS = (None, 1, 5, 32)


def _rail_case(prefix_lens, l, h, kv_dtype, seed):
    g = torch.Generator().manual_seed(seed)
    bs, t = len(prefix_lens), len(prefix_lens) * l
    cols = torch.randn(t, h * D + D + 64, generator=g).to(DEVICE, torch.bfloat16)
    q = cols[:, : h * D].view(t, h, D)
    k = cols[:, h * D : h * D + D].view(t, 1, D)
    v = k[..., :DV]
    slots = sum(prefix_lens) + 7
    kbuf = torch.randn(slots, 1, D, generator=g).to(DEVICE).to(kv_dtype)
    kv_indptr = torch.zeros(bs + 1, dtype=torch.int32)
    kv_indptr[1:] = torch.cumsum(torch.tensor(prefix_lens), 0)
    kv_indices = torch.randperm(slots, generator=g)[: sum(prefix_lens)]
    qo_indptr = torch.arange(0, (bs + 1) * l, l, dtype=torch.int32)
    return (
        q, k, v, kbuf, kbuf[..., :DV], qo_indptr.to(DEVICE), kv_indptr.to(DEVICE),
        kv_indices.to(DEVICE, torch.int64),
    )  # fmt: skip


def _rail_torch_ref(case, l, window):
    q, k, v, kbuf, vbuf, _, kv_indptr, kv_indices = case
    out = torch.empty(q.shape[0], q.shape[1], DV, device=q.device)
    for b in range(kv_indptr.numel() - 1):
        lo, hi = kv_indptr[b].item(), kv_indptr[b + 1].item()
        p, loc, rows = hi - lo, kv_indices[lo:hi], slice(b * l, (b + 1) * l)
        keys = torch.cat([kbuf[loc, 0].float(), k[rows, 0].float()])
        vals = torch.cat([vbuf[loc, 0].float(), v[rows, 0].float()])
        s = torch.einsum("lhd,nd->lhn", q[rows].float(), keys) * SM_SCALE
        m = torch.arange(l, device=q.device)[:, None]
        n = torch.arange(p + l, device=q.device)[None, :]
        vis = torch.where(n < p, p + m <= n + window, n - p <= m)
        s = s.masked_fill(~vis[:, None, :], float("-inf"))
        out[rows] = torch.einsum("lhn,nv->lhv", s.softmax(-1), vals)
    return out


def _packed(case, l, window, **knobs):
    q, k, v, kbuf, vbuf, qo_indptr, kv_indptr, kv_indices = case
    reason = dsv.packed_unsupported_reason(
        q, k, v, kbuf, vbuf, qo_indptr, l, causal=True, sinks=None, logit_cap=0.0,
        xai_temperature_len=-1, score_mod=None, sliding_window_size=window,
        tile_heads=knobs.get("tile_heads"),
    )  # fmt: skip
    assert reason is None, reason
    o = torch.full((q.shape[0], q.shape[1], DV), float("nan"), device=q.device)
    o = o.to(q.dtype)
    dsv.draft_swa_packed_fwd(
        q, k, v, o, kbuf, vbuf, qo_indptr, kv_indptr, kv_indices, l, SM_SCALE,
        window, **knobs,
    )  # fmt: skip
    return o.float()


def _stock(fwd, case, l, window, **kwargs):
    q, k, v, kbuf, vbuf, qo_indptr, kv_indptr, kv_indices = case
    o = torch.empty(q.shape[0], q.shape[1], DV, dtype=q.dtype, device=q.device)
    ran = fwd(
        q.contiguous(), k.contiguous(), v.contiguous(), o, kbuf, vbuf, qo_indptr,
        kv_indptr, kv_indices, None, True, None, l, 1.0, 1.0, SM_SCALE,
        sliding_window_size=window, bf16_dot=True, **kwargs,
    )  # fmt: skip
    return o.float(), ran


class TestPackedRail(CustomTestCase):
    def _check(self, prefix_lens, l, window, h=12, kv_dtype=FP8):
        case = _rail_case(prefix_lens, l, h, kv_dtype, seed=len(prefix_lens) * 131 + l)
        ref = _rail_torch_ref(case, l, window)
        extend, _ = _stock(extend_attention_fwd, case, l, window)
        self.assertLess((extend - ref).abs().max().item(), TOL)
        draft, ran = _stock(
            verify_mla_draft_fwd, case, l, window, max_bs=len(prefix_lens)
        )
        for tile_heads in TILE_HEADS:
            for n_splits in SPLITS:
                tag = (prefix_lens[:4], l, window, h, kv_dtype, tile_heads, n_splits)
                out = _packed(case, l, window, tile_heads=tile_heads, n_splits=n_splits)
                self.assertFalse(out.isnan().any().item(), tag)
                self.assertLess((out - ref).abs().max().item(), TOL, tag)
                self.assertLess((out - extend).abs().max().item(), TOL, tag)
                if ran:
                    self.assertLess((out - draft).abs().max().item(), TOL, tag)

    def test_batch1_windows(self):
        for window in (1024, 2048):
            for l in (5, 8):
                for p in (window, window - 1, window // 3 + 5, 1, 0):
                    self._check([p], l, window)

    def test_batches(self):
        g = torch.Generator().manual_seed(0)
        for bs in (4, 16, 48):
            for window, l in ((2048, 8), (1024, 5)):
                lens = torch.randint(0, window + 1, (bs,), generator=g).tolist()
                lens[0], lens[1] = window, 0
                self._check(lens, l, window)

    def test_bf16_cache_and_dcp_head_count(self):
        self._check([2048, 100], 8, 2048, kv_dtype=torch.bfloat16)
        self._check([2048, 100, 0], 8, 2048, h=96)


def _window_case(seq_lens, l, h, dcp_size, ring_rows, kv_dtype, seed, floors=None):
    g = torch.Generator().manual_seed(seed)
    bs, t = len(seq_lens), len(seq_lens) * l
    q = torch.randn(t, h, D, generator=g).to(DEVICE, torch.bfloat16)
    pool_reqs = bs + 3
    req_pool_indices = torch.randperm(pool_reqs, generator=g)[:bs].to(torch.int64)
    positions = torch.cat([torch.arange(s, s + l, dtype=torch.int64) for s in seq_lens])
    max_pos = max(seq_lens) + l
    if ring_rows:
        slots = 1 + pool_reqs * ring_rows
        req_to_token = torch.zeros(pool_reqs, 1, dtype=torch.int32)
    else:
        local = torch.randperm(pool_reqs * (max_pos // dcp_size + 2), generator=g)
        local = local.view(pool_reqs, -1)
        pos = torch.arange(max_pos)
        req_to_token = local[:, pos // dcp_size] * dcp_size + pos % dcp_size
        req_to_token = req_to_token.to(torch.int32)
        slots = local.numel()
    kbuf = torch.randn(slots, 1, D, generator=g).to(DEVICE).to(kv_dtype)
    min_pos = None
    if floors is not None:
        min_pos = torch.zeros(pool_reqs, dtype=torch.int64)
        min_pos[req_pool_indices] = torch.tensor(floors)
        min_pos = min_pos.to(DEVICE)
    return (
        q, kbuf, positions.to(DEVICE), req_pool_indices.to(DEVICE),
        req_to_token.to(DEVICE), min_pos,
    )  # fmt: skip


class TestPackedWindowPartial(CustomTestCase):
    def _check(
        self, seq_lens, l, window, dcp_rank, ring=True, h=96, kv_dtype=FP8,
        floors=None, dcp_size=8,
    ):  # fmt: skip
        ring_rows = -(-(window + 1 + l) // dcp_size) if ring else 0
        q, kbuf, positions, rpi, r2t, min_pos = _window_case(
            seq_lens, l, h, dcp_size, ring_rows, kv_dtype, len(seq_lens) * 17 + l,
            floors,
        )  # fmt: skip
        indices, counts = mla_window_sparse_indices(
            req_to_token=r2t, req_pool_indices=rpi, positions=positions,
            window_left=window, dcp_size=dcp_size, dcp_rank=dcp_rank, page_size=1,
            ring_rows_per_req=ring_rows, min_pos=min_pos,
        )  # fmt: skip
        # MlaDcpWindowVerify.forward's stock launch
        stock_out, stock_lse = triton_sparse_mla_fwd(
            q_nope=q[..., :DV], q_rope=q[..., DV:], kv=kbuf,
            indices=indices.unsqueeze(1), sm_scale=SM_SCALE, d_v=DV,
            return_lse=True, bf16_dot=True,
        )  # fmt: skip
        stock_out, stock_lse = (
            stock_out.squeeze(0).float(),
            stock_lse * math.log2(math.e),
        )
        ref = torch.zeros(q.shape[0], h, DV, device=q.device)
        for r in range(q.shape[0]):
            loc = indices[r, : counts[r]].long()
            if loc.numel():
                s = q[r].float() @ kbuf[loc, 0].float().T * SM_SCALE
                ref[r] = s.softmax(-1) @ kbuf[loc, 0, :DV].float()
        owned = counts > 0
        for tile_heads in TILE_HEADS:
            for n_splits in (None, 3):
                tag = (seq_lens[:4], l, window, dcp_rank, ring, tile_heads, n_splits)
                out, lse = dsv.draft_swa_window_partial_fwd(
                    q, kbuf, kbuf[..., :DV], positions, rpi, rows_per_req=l,
                    window=window, sm_scale=SM_SCALE, dcp_size=dcp_size,
                    dcp_rank=dcp_rank, req_to_token=r2t, ring_rows_per_req=ring_rows,
                    min_pos=min_pos, tile_heads=tile_heads, n_splits=n_splits,
                )  # fmt: skip
                out = out.float()
                self.assertLess((out - ref).abs().max().item(), TOL, tag)
                self.assertTrue((lse[~owned] == float("-inf")).all().item(), tag)
                self.assertTrue((out[~owned] == 0).all().item(), tag)
                if owned.any():
                    self.assertLess(
                        (out[owned] - stock_out[owned]).abs().max().item(), TOL, tag
                    )
                    self.assertLess(
                        (lse[owned] - stock_lse[owned]).abs().max().item(), 5e-3, tag
                    )

    def test_ring(self):
        for window in (1024, 2048):
            for l, seq in ((8, 5 * window + 3), (5, window + 11), (8, 300), (5, 0)):
                self._check([seq], l, window, (seq + l) % 8)
        self._check([5000, 900, 4000, 20], 8, 1024, 3, floors=[4600, 0, 4003, 26])

    def test_req_to_token_rows(self):
        for rank in (0, 7):
            self._check([2500, 100, 0, 2047], 8, 2048, rank, ring=False)

    def test_batches(self):
        g = torch.Generator().manual_seed(7)
        for bs, l in ((16, 8), (48, 5)):
            seqs = torch.randint(0, 6000, (bs,), generator=g).tolist()
            self._check(seqs, l, 2048, 2)

    def test_bf16_cache(self):
        self._check([1500, 7], 8, 1024, 5, kv_dtype=torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
