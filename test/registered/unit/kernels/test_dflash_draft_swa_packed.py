"""The packed DFlash draft sliding-window verify kernels (the absorbed-MLA shape of
the K3.1 draft: 576 = 512 + 64 qk dim, one shared KV head, FP8 or BF16 cache) must
match the paths they replace: ``extend_attention_fwd`` (BF16 dots over the window
rail) without DCP, and a softmax over ``mla_window_sparse_indices``'s key lists
under DCP (the draft KV ring or req_to_token rows). Runs the Triton kernels in the
interpreter on CPU, where it also reports the largest errors."""

import math
import os
import subprocess
import sys
import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.attention import dflash_draft_swa_verify as dsv
from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.kernels.ops.attention.mla_window_indices import mla_window_sparse_indices
from sglang.srt.environ import envs
from sglang.srt.layers.attention.triton_draft_hip import (
    DraftSwaVerify,
    MlaDcpWindowVerify,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=600, suite="base-a-test-cpu")

_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
_IN_INTERPRETER = unittest.skipUnless(_INTERPRET, "runs in the interpreter process")
FP8 = torch.float8_e4m3fn
# K3.1 DFlash2 draft on a TP8 rank: absorbed MLA, 96 / 8 heads.
H, D, DV = 12, 576, 512
SM_SCALE = 192**-0.5
# Both paths feed BF16 probabilities to the PV dot (in a different tile order) and
# round the output to BF16, whose half-ulp at the |out| <= 8 seen here is 2^-6.
TOL_ABS, TOL_REL = 5e-2, 2e-2
_WORST = {}


def _patch_interpreter_dot():
    """The interpreter's tl.dot multiplies the raw bit patterns of BF16 operands
    (it widens only FP8); widen every non-native float operand to fp32 first."""
    import numpy as np
    import triton.language as tl
    from triton.runtime import interpreter as ti

    def create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        def wide(x):
            if x.dtype.scalar in (tl.float32, tl.float64):
                return x.data
            return ti._convert_float(x.data, x.dtype.scalar, tl.float32, None).view(
                np.float32
            )

        out = np.matmul(wide(a), wide(b), dtype=d.data.dtype) + d.data
        return ti.TensorHandle(out, d.dtype.scalar)

    ti.InterpreterBuilder.create_dot = create_dot


if _INTERPRET:
    _patch_interpreter_dot()


def _note(name, out, ref):
    err = (out.float() - ref.float()).abs()
    abs_err = err.max().item()
    rel_err = (err.max() / ref.float().abs().max().clamp_min(1e-9)).item()
    worst = _WORST.setdefault(name, [0.0, 0.0, 0])
    worst[0], worst[1], worst[2] = (
        max(worst[0], abs_err),
        max(worst[1], rel_err),
        worst[2] + 1,
    )
    return abs_err, rel_err


def _kv_pool(slots, kv_dtype, g, d=D, dv=DV):
    """An MLA pool: one [slots, 1, d] buffer whose V is its first dv columns."""
    kbuf = torch.randn(slots, 1, d, generator=g).to(kv_dtype)
    return kbuf, kbuf[..., :dv]


def _block(bs, l, g, h=H, d=D, dv=DV):
    """q / k / v as strided column slices of one projection output."""
    t = bs * l
    cols = torch.randn(t, h * d + d + 64, generator=g).to(torch.bfloat16)
    q = cols[:, : h * d].view(t, h, d)
    k = cols[:, h * d : h * d + d].view(t, 1, d)
    return q, k, k[..., :dv]


def _rail_case(prefix_lens, l, kv_dtype, seed, **dims):
    """A verify block over each request's window rail of ``prefix_lens`` keys."""
    g = torch.Generator().manual_seed(seed)
    bs = len(prefix_lens)
    q, k, v = _block(bs, l, g, **dims)
    slots = sum(prefix_lens) + 7
    kbuf, vbuf = _kv_pool(slots, kv_dtype, g, **{x: dims[x] for x in dims if x != "h"})
    kv_indptr = torch.zeros(bs + 1, dtype=torch.int32)
    kv_indptr[1:] = torch.cumsum(torch.tensor(prefix_lens), 0)
    kv_indices = torch.randperm(slots, generator=g)[: sum(prefix_lens)].to(torch.int64)
    qo_indptr = torch.arange(0, (bs + 1) * l, l, dtype=torch.int32)
    return q, k, v, kbuf, vbuf, qo_indptr, kv_indptr, kv_indices


def _rail_torch_ref(case, l, window):
    """fp32: row m of a request with P rail keys sees rail key n iff
    P + m <= n + W and block key j iff j <= m."""
    q, k, v, kbuf, vbuf, _, kv_indptr, kv_indices = case
    out = torch.empty(q.shape[0], q.shape[1], vbuf.shape[-1])
    for b in range(kv_indptr.numel() - 1):
        lo, hi = kv_indptr[b].item(), kv_indptr[b + 1].item()
        p = hi - lo
        loc = kv_indices[lo:hi]
        rows = slice(b * l, (b + 1) * l)
        keys = torch.cat([kbuf[loc, 0].float(), k[rows, 0].float()])
        vals = torch.cat([vbuf[loc, 0].float(), v[rows, 0].float()])
        s = torch.einsum("lhd,nd->lhn", q[rows].float(), keys) * SM_SCALE
        m = torch.arange(l)[:, None]
        n = torch.arange(p + l)[None, :]
        in_window = p + m <= n + window if window > 0 else n >= 0
        vis = torch.where(n < p, in_window, n - p <= m)
        s = s.masked_fill(~vis[:, None, :], float("-inf"))
        out[rows] = torch.einsum("lhn,nv->lhv", s.softmax(-1), vals)
    return out


def _run_rail(case, l, window, **knobs):
    q, k, v, kbuf, vbuf, qo_indptr, kv_indptr, kv_indices = case
    reason = dsv.packed_unsupported_reason(
        q, k, v, kbuf, vbuf, qo_indptr, l, causal=True, sinks=None, logit_cap=0.0,
        xai_temperature_len=-1, score_mod=None, sliding_window_size=window,
        tile_heads=knobs.get("tile_heads"),
    )  # fmt: skip
    assert reason is None, reason
    o = torch.full((q.shape[0], q.shape[1], vbuf.shape[-1]), float("nan")).to(q.dtype)
    dsv.draft_swa_packed_fwd(
        q, k, v, o, kbuf, vbuf, qo_indptr, kv_indptr, kv_indices, l, SM_SCALE,
        window, **knobs,
    )  # fmt: skip
    return o


def _run_extend_reference(case, l, window):
    """The Triton path the kernel replaces (TritonAttnBackend.forward_extend's
    last resort, with the draft's BF16 dots)."""
    q, k, v, kbuf, vbuf, qo_indptr, kv_indptr, kv_indices = case
    o = torch.empty(q.shape[0], q.shape[1], vbuf.shape[-1], dtype=q.dtype)
    extend_attention_fwd(
        q.contiguous(), k.contiguous(), v.contiguous(), o, kbuf, vbuf, qo_indptr,
        kv_indptr, kv_indices, None, True, None, l, 1.0, 1.0, SM_SCALE,
        sliding_window_size=window, bf16_dot=True,
    )  # fmt: skip
    return o


@_IN_INTERPRETER
class TestPackedRail(CustomTestCase):
    """dcp_size 1: the window rail plus the block's own keys."""

    def _check(self, prefix_lens, l, window, kv_dtype=FP8, extend=True, **knobs):
        case = _rail_case(prefix_lens, l, kv_dtype, seed=len(prefix_lens) * 131 + l)
        out = _run_rail(case, l, window, **knobs)
        self.assertFalse(out.float().isnan().any())
        abs_err, rel_err = _note(
            "rail vs torch fp32", out, _rail_torch_ref(case, l, window)
        )
        self.assertLess(abs_err, TOL_ABS, (prefix_lens, l, window, knobs))
        if extend:
            ref = _run_extend_reference(case, l, window)
            abs_err, rel_err = _note("rail vs extend_attention_fwd", out, ref)
            self.assertLess(abs_err, TOL_ABS, (prefix_lens, l, window, knobs))
            self.assertLess(rel_err, TOL_REL, (prefix_lens, l, window, knobs))

    def test_batch1_full_and_partial_windows(self):
        for window in (1024, 2048):
            for l in (5, 8):
                # a full rail, one short of it, and a partly filled window
                for p in (window, window - 1, window // 3 + 5):
                    self._check([p], l, window)

    def test_short_and_empty_prefixes(self):
        for l in (5, 8):
            self._check([0], l, 2048)
            self._check([1], l, 2048)
            self._check([63, 64, 65, 0], l, 1024)

    def test_batch4_mixed_fill(self):
        self._check([2048, 700, 1, 2047], 8, 2048)
        self._check([1024, 1024, 300, 0], 5, 1024)

    def test_batch16(self):
        g = torch.Generator().manual_seed(16)
        lens = torch.randint(0, 1025, (16,), generator=g).tolist()
        lens[0], lens[1] = 1024, 0
        self._check(lens, 8, 1024)
        self._check([2048] * 16, 5, 2048, extend=False)

    def test_batch48(self):
        g = torch.Generator().manual_seed(48)
        lens = torch.randint(0, 1025, (48,), generator=g).tolist()
        lens[0], lens[1] = 1024, 0
        self._check(lens, 8, 1024, extend=False)
        self._check(lens[:24] + [1024] * 24, 5, 1024)

    def test_bf16_cache(self):
        self._check([2048, 100], 8, 2048, kv_dtype=torch.bfloat16)

    def test_split_and_tile_overrides(self):
        """Any split count / head tile gives the same rows (the A/B knobs)."""
        for knobs in (
            dict(n_splits=1),
            dict(n_splits=3),
            dict(n_splits=32),
            dict(tile_heads=2),
            dict(tile_heads=4),
            dict(tile_heads=8, n_splits=5),
        ):
            self._check([1024, 37], 8, 1024, extend=False, **knobs)

    def test_unwindowed_and_other_dims(self):
        """No window (a full-attention draft layer) and the 192 = 128 + 64 and
        power-of-two qk dims."""
        self._check([300, 0, 77], 8, 0, extend=False)
        for d, dv, h in ((192, 128, 12), (256, 256, 6), (128, 64, 96)):
            dims = dict(h=h, d=d, dv=dv)
            case = _rail_case([200, 64], 8, FP8, seed=d, **dims)
            out = _run_rail(case, 8, 128)
            abs_err, _ = _note("rail vs torch fp32", out, _rail_torch_ref(case, 8, 128))
            self.assertLess(abs_err, TOL_ABS, dims)


def _window_case(bs, l, h, seq_lens, dcp_size, ring_rows, kv_dtype, seed, floors=None):
    """A DCP verify block: request b's rows sit at positions seq_lens[b] + [0, l).
    Keys live in the draft KV ring (``ring_rows`` a request) or at req_to_token."""
    g = torch.Generator().manual_seed(seed)
    q, _, _ = _block(bs, l, g, h=h)
    pool_reqs = bs + 3
    req_pool_indices = torch.randperm(pool_reqs, generator=g)[:bs].to(torch.int64)
    positions = torch.cat([torch.arange(s, s + l, dtype=torch.int64) for s in seq_lens])
    max_pos = max(seq_lens) + l
    if ring_rows:
        slots = 1 + pool_reqs * ring_rows
        req_to_token = torch.zeros(pool_reqs, 1, dtype=torch.int32)
    else:
        # global slot ids; position p of a request sits on rank p % dcp_size at
        # local slot (id // dcp_size)
        local = torch.randperm(pool_reqs * (max_pos // dcp_size + 2), generator=g)
        local = local.view(pool_reqs, -1)
        pos = torch.arange(max_pos)
        req_to_token = (local[:, pos // dcp_size] * dcp_size + pos % dcp_size).to(
            torch.int32
        )
        slots = local.numel()
    kbuf, vbuf = _kv_pool(slots, kv_dtype, g)
    min_pos = None
    if floors is not None:
        min_pos = torch.zeros(pool_reqs, dtype=torch.int64)
        min_pos[req_pool_indices] = torch.tensor(floors)
    return q, kbuf, vbuf, positions, req_pool_indices, req_to_token, min_pos


def _window_ref(case, l, window, dcp_size, dcp_rank, ring_rows):
    """fp32 softmax over the key list ``mla_window_sparse_indices`` builds for
    each row (what MlaDcpWindowVerify hands triton_sparse_mla_fwd); natural LSE."""
    q, kbuf, vbuf, positions, req_pool_indices, req_to_token, min_pos = case
    indices, counts = mla_window_sparse_indices(
        req_to_token=req_to_token,
        req_pool_indices=req_pool_indices,
        positions=positions,
        window_left=window,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
        page_size=1,
        ring_rows_per_req=ring_rows,
        min_pos=min_pos,
    )
    t, h, _ = q.shape
    out = torch.zeros(t, h, vbuf.shape[-1])
    lse = torch.full((t, h), float("-inf"))
    for r in range(t):
        loc = indices[r, : counts[r]].long()
        if loc.numel() == 0:
            continue
        s = q[r].float() @ kbuf[loc, 0].float().T * SM_SCALE
        lse[r] = torch.logsumexp(s, -1)
        out[r] = s.softmax(-1) @ vbuf[loc, 0].float()
    return out, lse, counts


@_IN_INTERPRETER
class TestPackedWindowPartial(CustomTestCase):
    """dcp_size > 1 (and the same addressing at 1): rank-local partials."""

    def _check(
        self, seq_lens, l, window, dcp_size, dcp_rank, ring_rows=0, h=96,
        kv_dtype=FP8, floors=None, **knobs
    ):  # fmt: skip
        bs = len(seq_lens)
        case = _window_case(
            bs, l, h, seq_lens, dcp_size, ring_rows, kv_dtype,
            seed=bs * 17 + l + dcp_rank, floors=floors,
        )  # fmt: skip
        q, kbuf, vbuf, positions, req_pool_indices, req_to_token, min_pos = case
        reason = dsv.window_partial_unsupported_reason(
            q, kbuf, vbuf, l, window, dcp_size=dcp_size,
            tile_heads=knobs.get("tile_heads"),
        )  # fmt: skip
        self.assertIsNone(reason)
        out, lse = dsv.draft_swa_window_partial_fwd(
            q, kbuf, vbuf, positions, req_pool_indices, rows_per_req=l,
            window=window, sm_scale=SM_SCALE, dcp_size=dcp_size, dcp_rank=dcp_rank,
            req_to_token=req_to_token, ring_rows_per_req=ring_rows, min_pos=min_pos,
            **knobs,
        )  # fmt: skip
        ref_out, ref_lse, counts = _window_ref(
            case, l, window, dcp_size, dcp_rank, ring_rows
        )
        tag = (seq_lens, l, window, dcp_size, dcp_rank, ring_rows, knobs)
        abs_err, _ = _note("window partial vs torch fp32", out, ref_out)
        self.assertLess(abs_err, TOL_ABS, tag)
        empty = counts == 0
        self.assertTrue((lse[empty] == float("-inf")).all(), tag)
        self.assertTrue((out[empty].float() == 0).all(), tag)
        if not empty.all():
            nats = lse[~empty] / math.log2(math.e)
            lse_err = (nats - ref_lse[~empty]).abs().max().item()
            worst = _WORST.setdefault("window partial lse (nats)", [0.0, 0.0, 0])
            worst[0], worst[2] = max(worst[0], lse_err), worst[2] + 1
            self.assertLess(lse_err, 2e-3, tag)

    def test_dcp8_ring_wrap(self):
        """The ring holds window + block rows a rank, so a long request wraps it."""
        for window in (1024, 2048):
            ring_rows = -(-(window + 1 + 8) // 8)
            for l, seq in ((8, 5 * window + 3), (5, window + 11), (8, 300), (5, 0)):
                self._check([seq], l, window, 8, (seq + l) % 8, ring_rows=ring_rows)

    def test_dcp8_ring_floor(self):
        """min_pos (a prefix-cache hit the ring never held) floors the window."""
        ring_rows = -(-(1024 + 1 + 8) // 8)
        self._check(
            [5000, 900, 4000, 20], 8, 1024, 8, 3, ring_rows=ring_rows,
            floors=[4600, 0, 4003, 26],
        )  # fmt: skip

    def test_dcp8_req_to_token_rows(self):
        for rank in (0, 7):
            self._check([2500, 100, 0, 2047], 8, 2048, 8, rank)
        self._check([1500, 7], 5, 1024, 8, 5)

    def test_dcp8_batches(self):
        ring_rows = -(-(1024 + 1 + 8) // 8)
        g = torch.Generator().manual_seed(7)
        for bs in (16, 48):
            seqs = torch.randint(0, 6000, (bs,), generator=g).tolist()
            self._check(seqs, 8 if bs == 16 else 5, 1024, 8, 2, ring_rows=ring_rows)

    def test_dcp1_and_splits(self):
        """dcp_size 1 walks the whole window, here split and merged in stage 2."""
        self._check([3000, 100], 8, 1024, 1, 0, h=12)
        self._check([3000, 100], 8, 1024, 1, 0, h=12, ring_rows=1024 + 1 + 8)
        for knobs in (dict(n_splits=3), dict(n_splits=2, tile_heads=8)):
            self._check([4100, 7], 5, 2048, 8, 1, ring_rows=258, **knobs)

    def test_bf16_cache(self):
        self._check([1500, 7], 8, 1024, 8, 5, kv_dtype=torch.bfloat16)


class TestPackedGate(CustomTestCase):
    def _reason(self, h=12, d=576, dv=512, l=8, bs=2, kv_dtype=FP8, window=2048, **kw):
        def t(*shape, dtype=torch.bfloat16):
            return torch.empty(*shape, dtype=dtype, device="meta")

        kbuf = t(64, kw.pop("kv_heads", 1), d, dtype=kv_dtype)
        args = dict(
            causal=True, sinks=None, logit_cap=0.0, xai_temperature_len=-1,
            score_mod=None, sliding_window_size=window,
        )  # fmt: skip
        args.update(kw)
        return dsv.packed_unsupported_reason(
            t(bs * l, h, d), t(bs * l, 1, d), t(bs * l, 1, dv), kbuf, kbuf[..., :dv],
            torch.empty(bs + 1, device="meta"), l, **args,
        )  # fmt: skip

    def test_accepts_the_k31_draft(self):
        for h in (12, 96):
            for l in (5, 8):
                for kv_dtype in (FP8, torch.bfloat16):
                    for window in (1024, 2048, -1):
                        self.assertIsNone(
                            self._reason(h=h, l=l, kv_dtype=kv_dtype, window=window)
                        )
        self.assertIsNone(self._reason(d=192, dv=128))
        self.assertIsNone(self._reason(h=7, d=256, dv=256, l=1))

    def test_the_pr_gate_rejects_it(self):
        """The three reasons upstream's can_handle refuses the K3.1 draft."""

        def t(*shape, dtype=torch.bfloat16):
            return torch.empty(*shape, dtype=dtype, device="meta")

        def upstream(h, d, dv, kv_dtype):
            kbuf = t(64, 1, d, dtype=kv_dtype)
            return dsv.can_handle(
                t(16, h, d), t(16, 1, d), t(16, 1, dv), kbuf, kbuf[..., :dv],
                torch.empty(3, device="meta"), 8, causal=True, sinks=None,
                logit_cap=0.0, xai_temperature_len=-1, score_mod=None,
            )  # fmt: skip

        self.assertTrue(upstream(16, 256, 256, torch.bfloat16))
        self.assertFalse(upstream(16, 256, 256, FP8))  # cache dtype
        self.assertFalse(upstream(12, 256, 256, torch.bfloat16))  # 96 rows
        self.assertFalse(upstream(16, 576, 512, torch.bfloat16))  # qk / v dim

    def test_rejects(self):
        for kw, word in (
            (dict(causal=False), "causal"),
            (dict(sinks=torch.empty(1)), "sinks"),
            (dict(logit_cap=30.0), "logit cap"),
            (dict(xai_temperature_len=8), "xai"),
            (dict(kv_heads=2), "KV heads"),
            (dict(d=200), "qk dim"),
            (dict(d=520), "qk dim"),  # 512 + 8: tail under tl.dot's 16
            (dict(dv=1024), "v dim"),
            (dict(l=17), "rows a request"),
            (dict(kv_dtype=torch.float32), "dtype"),
            (dict(window=4), "window"),
            (dict(tile_heads=3), "tile"),
            (dict(tile_heads=1), "tile"),
            (dict(tile_heads=16), "tile"),
        ):
            reason = self._reason(**kw)
            self.assertIsNotNone(reason, kw)
            self.assertIn(word, reason, kw)

    def test_tile_and_split_plan(self):
        # 2 / 4 / 8 heads x 8 rows: 16..64-row tiles of the 576-dim q
        self.assertEqual(dsv.packed_tile_heads(12, 8, 576, 512), [2, 4, 8])
        self.assertEqual(dsv.packed_tile_heads(96, 8, 576, 512), [2, 4, 8])
        self.assertEqual(dsv.packed_tile_heads(12, 1, 576, 512), [16])
        self.assertEqual(dsv.packed_tile_heads(1, 16, 256, 256), [1])
        self.assertEqual(dsv.packed_tile_heads(8, 16, 256, 256), [1, 2, 4])
        # a TP8 rank (12 heads x 8 rows): (batch, window) -> (heads a tile, splits)
        for bs, window, plan in (
            (1, 2048, (2, 32)), (2, 2048, (2, 32)), (4, 2048, (4, 32)),
            (8, 2048, (8, 32)), (16, 2048, (8, 16)), (48, 2048, (8, 5)),
            (1, 1024, (2, 16)), (4, 1024, (2, 16)), (16, 1024, (8, 16)),
            (48, 1024, (8, 4)), (1, 512, (2, 1)), (48, 256, (2, 1)),
        ):  # fmt: skip
            self.assertEqual(
                dsv.packed_plan(bs, 12, 8, 576, 512, window), plan, (bs, window)
            )
        # a DCP8 rank (96 heads) owns (W + L) / 8 keys: one direct launch
        for bs, heads in ((1, 2), (8, 2), (16, 4), (32, 8), (48, 8)):
            for window in (1024, 2048):
                self.assertEqual(
                    dsv.packed_plan(bs, 96, 8, 576, 512, (window + 8) // 8),
                    (heads, 1),
                    (bs, window),
                )

    def test_window_partial_gate(self):
        def t(*shape, dtype=torch.bfloat16):
            return torch.empty(*shape, dtype=dtype, device="meta")

        kbuf = t(64, 1, 576, dtype=FP8)
        ok = dict(dcp_size=8)
        reason = dsv.window_partial_unsupported_reason
        self.assertIsNone(reason(t(16, 96, 576), kbuf, kbuf[..., :512], 8, 2048, **ok))
        self.assertIsNone(reason(t(10, 96, 576), kbuf, kbuf[..., :512], 5, 1024, **ok))
        self.assertIn(
            "window", reason(t(16, 96, 576), kbuf, kbuf[..., :512], 8, -1, **ok)
        )
        self.assertIn(
            "ragged", reason(t(15, 96, 576), kbuf, kbuf[..., :512], 8, 2048, **ok)
        )
        self.assertIn(
            "qk dim", reason(t(16, 96, 200), t(64, 1, 200), t(64, 1, 128), 8, 64, **ok)
        )


def _backend(kbuf, qo_indptr=None, dcp_size=1, dcp_rank=0, req_to_token=None):
    """The slice of TritonAttnBackend that DraftSwaVerify reads."""
    backend = SimpleNamespace(
        forward_metadata=SimpleNamespace(
            custom_mask=None, qo_indptr=qo_indptr, max_extend_len=None
        ),
        kv_layers=SimpleNamespace(
            read=lambda layer_id: SimpleNamespace(
                key=lambda: kbuf, value=lambda: kbuf[..., :DV]
            )
        ),
        token_to_kv_pool=SimpleNamespace(get_key_buffer=lambda layer_id: kbuf),
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
        req_to_token=req_to_token,
        page_size=1,
        runner_ids=SimpleNamespace(full_v2p_table=None),
        draft_swa_verify=None,
    )
    backend.draft_swa_verify = DraftSwaVerify(backend)
    return backend


def _layer(h, window, d=D, dv=DV):
    return SimpleNamespace(
        layer_id=0, tp_q_head_num=h, tp_k_head_num=1, tp_v_head_num=1,
        qk_head_dim=d, v_head_dim=dv, scaling=SM_SCALE, xai_temperature_len=-1,
        sliding_window_size=window,
    )  # fmt: skip


_RAIL_ARGS = dict(
    causal=True, sinks=None, logits_soft_cap=0.0, score_mod=None, aux_tensors=None,
    unit_scales=True,
)  # fmt: skip


class TestDraftSwaVerifyFallback(CustomTestCase):
    """What the backend hook does with a block the kernels cannot serve."""

    def test_switches_default_off(self):
        self.assertFalse(envs.SGLANG_ROCM_ENABLE_DFLASH_DRAFT_SWA_VERIFY.get())
        self.assertEqual(envs.SGLANG_ROCM_DFLASH_DRAFT_SWA_VERIFY_SPLITS.get(), 0)
        self.assertEqual(envs.SGLANG_ROCM_DFLASH_DRAFT_SWA_VERIFY_TILE_HEADS.get(), 0)

    def test_rail_falls_back_once_per_reason(self):
        l, window = 8, 2048
        q, k, v, kbuf, _, qo_indptr, kv_indptr, kv_indices = _rail_case(
            [5, 9], l, FP8, seed=0
        )
        backend = _backend(kbuf, qo_indptr)
        backend.forward_metadata.max_extend_len = l
        swa = backend.draft_swa_verify
        o = torch.empty(q.shape[0], H * DV, dtype=q.dtype)
        rail = (q.reshape(-1, H * D), k, v, o, _layer(H, window), kv_indptr, kv_indices)
        log = "sglang.srt.layers.attention.triton_draft_hip"
        for kw, word in (
            (dict(unit_scales=False), "scaled KV"),
            (dict(causal=False), "non-causal"),
            (dict(sinks=torch.zeros(H)), "sinks"),
            (dict(aux_tensors=[torch.zeros(1)]), "aux tensors"),
        ):
            with self.assertLogs(log, level="INFO") as logs:
                self.assertFalse(
                    swa.forward_rail(*rail, window, **{**_RAIL_ARGS, **kw})
                )
            self.assertEqual(len(logs.records), 1)
            self.assertIn(word, logs.output[0])
            self.assertIn("stock Triton path", logs.output[0])
            with self.assertNoLogs(log, level="INFO"):
                self.assertFalse(
                    swa.forward_rail(*rail, window, **{**_RAIL_ARGS, **kw})
                )
        # a window shorter than the block: the block-block pairs are not all inside
        with self.assertLogs(log, level="INFO") as logs:
            self.assertFalse(swa.forward_rail(*rail, 4, **_RAIL_ARGS))
        self.assertIn("window 4", logs.output[0])

    def test_window_partial_falls_back(self):
        kbuf = torch.zeros(8, 1, 200, dtype=FP8)
        backend = _backend(kbuf, dcp_size=8, dcp_rank=1)
        q = torch.zeros(16, 96 * 200, dtype=torch.bfloat16)
        batch = SimpleNamespace(
            req_pool_indices=torch.zeros(2, dtype=torch.int64),
            positions=torch.zeros(16, dtype=torch.int64),
        )
        log = "sglang.srt.layers.attention.triton_draft_hip"
        with self.assertLogs(log, level="INFO") as logs:
            self.assertIsNone(
                backend.draft_swa_verify.forward_window_partial(
                    q, _layer(96, 2048, d=200, dv=128), batch, None
                )
            )
        self.assertIn("qk dim 200", logs.output[0])


@_IN_INTERPRETER
class TestDraftSwaVerifyBackend(CustomTestCase):
    """DraftSwaVerify hands the backend's tensors to the kernels unchanged."""

    def test_forward_rail(self):
        l, window = 8, 1024
        case = _rail_case([1024, 70], l, FP8, seed=3)
        q, k, v, kbuf, _, qo_indptr, kv_indptr, kv_indices = case
        backend = _backend(kbuf, qo_indptr)
        backend.forward_metadata.max_extend_len = l
        o = torch.full((q.shape[0], H * DV), float("nan")).to(q.dtype)
        ran = backend.draft_swa_verify.forward_rail(
            q.reshape(-1, H * D), k, v, o, _layer(H, window), kv_indptr, kv_indices,
            window, **_RAIL_ARGS,
        )  # fmt: skip
        self.assertTrue(ran)
        self.assertTrue(torch.equal(o.view(-1, H, DV), _run_rail(case, l, window)))

    def test_dcp_window_verify_takes_the_partials(self):
        l, window, dcp_size, dcp_rank, ring_rows = 8, 1024, 8, 5, 130
        case = _window_case(2, l, 96, [3000, 40], dcp_size, ring_rows, FP8, seed=9)
        q, kbuf, vbuf, positions, req_pool_indices, req_to_token, _ = case
        backend = _backend(
            kbuf, dcp_size=dcp_size, dcp_rank=dcp_rank, req_to_token=req_to_token
        )
        verify = MlaDcpWindowVerify(backend)
        verify.draft_kv_ring = SimpleNamespace(rows_per_req=ring_rows, min_pos=None)
        batch = SimpleNamespace(
            req_pool_indices=req_pool_indices,
            positions=positions,
            forward_mode=SimpleNamespace(is_target_verify=lambda: True),
        )
        out, lse = verify.forward(
            q.reshape(-1, 96 * D), _layer(96, window), batch, True
        )
        ref_out, ref_lse = dsv.draft_swa_window_partial_fwd(
            q, kbuf, vbuf, positions, req_pool_indices, rows_per_req=l, window=window,
            sm_scale=SM_SCALE, dcp_size=dcp_size, dcp_rank=dcp_rank,
            req_to_token=req_to_token, ring_rows_per_req=ring_rows,
        )  # fmt: skip
        self.assertEqual(out.shape, (2 * l, 96 * DV))
        self.assertTrue(torch.equal(out, ref_out.flatten(1)))
        self.assertTrue(torch.equal(lse, ref_lse))
        torch_out, torch_lse, counts = _window_ref(
            case, l, window, dcp_size, dcp_rank, ring_rows
        )
        self.assertLess(
            (out.float() - torch_out.flatten(1)).abs().max().item(), TOL_ABS
        )
        owned = counts > 0
        # base-2 LSE, as the DCP merge of Triton partials expects
        self.assertLess(
            (lse[owned] - torch_lse[owned] * math.log2(math.e)).abs().max().item(), 2e-3
        )


class TestUnderTritonInterpreter(CustomTestCase):
    def test_kernels_in_a_fresh_interpreter_process(self):
        # Triton reads TRITON_INTERPRET when each kernel is decorated, so a process
        # that already imported kernels (the CI runner preloads them) cannot switch.
        r = subprocess.run(
            [sys.executable, os.path.abspath(__file__)],
            # numpy's BLAS threads only contend at these tile sizes
            env={**os.environ, "TRITON_INTERPRET": "1", "OMP_NUM_THREADS": "4"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr[-4000:])
        self.assertIn("OK (skipped=1)", r.stderr)
        print(r.stdout[-2000:])


if _INTERPRET:
    # the launcher above is the one test skipped in the interpreter process
    TestUnderTritonInterpreter = unittest.skip("the launcher")(
        TestUnderTritonInterpreter
    )


def tearDownModule():
    for name, (abs_err, rel_err, n) in sorted(_WORST.items()):
        print(f"[packed draft verify] {name}: max abs {abs_err:.3e}, "
              f"max rel-to-peak {rel_err:.3e} over {n} comparisons")  # fmt: skip


if __name__ == "__main__":
    unittest.main()
