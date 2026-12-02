"""Benchmark: DFlash draft TARGET_VERIFY sliding-window attention.

``draft_swa_verify_fwd`` (split-KV, GQA-packed) vs ``extend_attention_fwd``,
the Triton backend path it replaces, on the window rail (P = min(seq, W)),
plus the one-launch ``fill_draft_verify_metadata`` on its own.

``benchmark_k31`` / ``benchmark_k31_dcp`` time the packed kernels on the K3.1
DFlash2 draft's shape (absorbed MLA, FP8 cache) against the paths they replace:
``verify_mla_draft_fwd`` and ``extend_attention_fwd`` on a TP8 rank, and
``triton_sparse_mla_fwd`` over ``mla_window_sparse_indices`` under DCP8.
"""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention.dflash_draft_swa_verify import (
    draft_swa_packed_fwd,
    draft_swa_verify_fwd,
    draft_swa_window_partial_fwd,
)
from sglang.kernels.ops.attention.dflash_draft_verify_metadata import (
    fill_draft_verify_metadata,
)
from sglang.kernels.ops.attention.dsa.triton_sparse_mla import triton_sparse_mla_fwd
from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.kernels.ops.attention.mla_window_indices import mla_window_sparse_indices
from sglang.kernels.ops.attention.verify_mla_draft import verify_mla_draft_fwd
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, stage="base-a-jit-kernel-benchmark", runner_config="amd")

HQ, HKV, D, L, WINDOW, PAGE = 4, 1, 128, 8, 4096, 64


def _inputs(batch, seq):
    t, p = batch * L, min(seq, WINDOW)
    qkv = torch.randn(t, (HQ + 2 * HKV) * D, device="cuda", dtype=torch.bfloat16)
    q, k, v = qkv.split([HQ * D, HKV * D, HKV * D], dim=-1)
    slots = batch * p
    kbuf = torch.randn(slots, HKV, D, device="cuda", dtype=torch.bfloat16)
    vbuf = torch.randn_like(kbuf)
    kv_indptr = torch.arange(0, (batch + 1) * p, p, dtype=torch.int32, device="cuda")
    kv_indices = torch.randperm(slots, device="cuda")
    qo_indptr = torch.arange(0, (batch + 1) * L, L, dtype=torch.int32, device="cuda")
    o = torch.empty(t, HQ, D, device="cuda", dtype=torch.bfloat16)
    q, k, v = q.view(t, HQ, D), k.view(t, HKV, D), v.view(t, HKV, D)
    return q, k, v, o, kbuf, vbuf, qo_indptr, kv_indptr, kv_indices


def _draft(q, k, v, o, kbuf, vbuf, qo, kvp, kvi):
    return draft_swa_verify_fwd(
        q, k, v, o, kbuf, vbuf, qo, kvp, kvi, L, D**-0.5, WINDOW
    )  # fmt: skip


def _extend(q, k, v, o, kbuf, vbuf, qo, kvp, kvi):
    extend_attention_fwd(
        q, k.contiguous(), v.contiguous(), o, kbuf, vbuf, qo, kvp, kvi, None,
        True, None, L, 1.0, 1.0, D**-0.5, sliding_window_size=WINDOW,
        page_size=PAGE,
    )  # fmt: skip
    return o


@marker.parametrize("seq", [512, 1024, 4096], [4096])
@marker.parametrize("batch", [1, 8, 32, 128], [1, 32])
@marker.benchmark("impl", ["draft", "extend"], gate=["draft"])
def benchmark(seq: int, batch: int, impl: str):
    fn = _draft if impl == "draft" else _extend
    args = _inputs(batch, seq)
    # Read-only q/k/v and the KV pool are cloned against L2 reuse; o is written.
    return marker.do_bench(fn, input_args=args, graph_clone_args=(0, 1, 2, 4, 5))


@marker.parametrize("seq", [1024, 4096, 90000], [4096])
@marker.parametrize("batch", [1, 8, 32, 128], [1, 32])
@marker.benchmark("impl", ["fused"])
def benchmark_metadata(seq: int, batch: int, impl: str):
    seq_lens = torch.full((batch,), seq, dtype=torch.int32, device="cuda")
    rpi = torch.randperm(batch, device="cuda")
    r2t = torch.randint(0, 10**6, (batch, seq), dtype=torch.int32, device="cuda")
    i64 = dict(dtype=torch.int64, device="cuda")
    i32 = dict(dtype=torch.int32, device="cuda")
    kwargs = dict(
        bs=batch,
        seq_lens=seq_lens,
        req_pool_indices=rpi,
        req_to_token=r2t,
        num_tokens_per_req=L,
        qo_indptr=torch.empty(batch + 1, **i64),
        kv_indptr=torch.empty(batch + 1, **i32),
        kv_indices=torch.empty(batch * seq, **i64),
        mask_indptr=torch.empty(batch + 1, **i64),
        window_size=WINDOW,
        window_kv_indptr=torch.empty(batch + 1, **i32),
        window_kv_indices=torch.empty(batch * min(seq, WINDOW), **i64),
        window_kv_offsets=torch.empty(batch, **i32),
    )
    return marker.do_bench(
        fill_draft_verify_metadata,
        input_kwargs=kwargs,
        graph_clone_kwargs=("seq_lens", "req_pool_indices", "req_to_token"),
        memory_output=None,
    )


# K3.1 DFlash2 draft: absorbed MLA (512 latent + 64 rope), one FP8 KV head.
K31_D, K31_DV, K31_SCALE = 576, 512, 192**-0.5
FP8 = torch.float8_e4m3fn


def _k31_rail_inputs(batch, window, rows, heads=12):
    t = batch * rows
    cols = torch.randn(t, heads * K31_D + K31_D, device="cuda", dtype=torch.bfloat16)
    q = cols[:, : heads * K31_D].view(t, heads, K31_D)
    k = cols[:, heads * K31_D :].view(t, 1, K31_D)
    slots = batch * window
    kbuf = torch.randn(slots, 1, K31_D, device="cuda").to(FP8)
    kv_indptr = torch.arange(
        0, (batch + 1) * window, window, dtype=torch.int32, device="cuda"
    )
    kv_indices = torch.randperm(slots, device="cuda")
    qo_indptr = torch.arange(
        0, (batch + 1) * rows, rows, dtype=torch.int32, device="cuda"
    )
    o = torch.empty(t, heads, K31_DV, device="cuda", dtype=torch.bfloat16)
    return q, k, k[..., :K31_DV], o, kbuf, qo_indptr, kv_indptr, kv_indices, window


def _k31_packed(q, k, v, o, kbuf, qo, kvp, kvi, window, tile_heads=None):
    return draft_swa_packed_fwd(
        q, k, v, o, kbuf, kbuf[..., :K31_DV], qo, kvp, kvi, q.shape[0] // (qo.numel() - 1),
        K31_SCALE, window, tile_heads=tile_heads,
    )  # fmt: skip


def _k31_stock(fwd, q, k, v, o, kbuf, qo, kvp, kvi, window, **kwargs):
    fwd(
        q, k.contiguous(), v.contiguous(), o, kbuf, kbuf[..., :K31_DV], qo, kvp,
        kvi, None, True, None, q.shape[0] // (qo.numel() - 1), 1.0, 1.0, K31_SCALE,
        sliding_window_size=window, bf16_dot=True, **kwargs,
    )  # fmt: skip
    return o


@marker.parametrize("rows", [5, 8], [8])
@marker.parametrize("window", [1024, 2048], [2048])
@marker.parametrize("batch", [1, 4, 16, 48], [1, 16, 48])
@marker.benchmark(
    "impl",
    ["packed", "packed_h2", "packed_h4", "packed_h8", "mla_draft", "extend"],
    gate=["packed"],
)
def benchmark_k31(rows: int, window: int, batch: int, impl: str):
    """One draft layer on a TP8 rank (12 heads) over a full window rail."""
    args = _k31_rail_inputs(batch, window, rows)
    if impl.startswith("packed"):
        tile_heads = int(impl[-1]) if impl[-1].isdigit() else None
        fn = lambda *a: _k31_packed(*a, tile_heads=tile_heads)  # noqa: E731
    elif impl == "mla_draft":
        fn = lambda *a: _k31_stock(verify_mla_draft_fwd, *a, max_bs=batch)  # noqa: E731
    else:
        fn = lambda *a: _k31_stock(extend_attention_fwd, *a)  # noqa: E731
    return marker.do_bench(fn, input_args=args, graph_clone_args=(0, 1, 4))


def _k31_dcp_inputs(batch, window, rows, heads=96, dcp_size=8, dcp_rank=3):
    t = batch * rows
    q = torch.randn(t, heads, K31_D, device="cuda", dtype=torch.bfloat16)
    ring_rows = -(-(window + 1 + rows) // dcp_size)
    kbuf = torch.randn(1 + batch * ring_rows, 1, K31_D, device="cuda").to(FP8)
    seq = 3 * window + 5
    positions = (seq + torch.arange(rows, device="cuda").repeat(batch) + 0).to(
        torch.int64
    )
    return dict(
        q=q,
        kbuf=kbuf,
        positions=positions,
        req_pool_indices=torch.arange(batch, device="cuda", dtype=torch.int64),
        req_to_token=torch.zeros(batch, 1, dtype=torch.int32, device="cuda"),
        min_pos=torch.zeros(batch, dtype=torch.int64, device="cuda"),
        window=window,
        rows=rows,
        ring_rows=ring_rows,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
    )


def _k31_dcp_packed(
    q, kbuf, positions, req_pool_indices, req_to_token, min_pos, window, rows,
    ring_rows, dcp_size, dcp_rank, tile_heads=None,
):  # fmt: skip
    return draft_swa_window_partial_fwd(
        q, kbuf, kbuf[..., :K31_DV], positions, req_pool_indices, rows_per_req=rows,
        window=window, sm_scale=K31_SCALE, dcp_size=dcp_size, dcp_rank=dcp_rank,
        req_to_token=req_to_token, ring_rows_per_req=ring_rows, min_pos=min_pos,
        tile_heads=tile_heads,
    )[0]  # fmt: skip


def _k31_dcp_stock(
    q, kbuf, positions, req_pool_indices, req_to_token, min_pos, window, rows,
    ring_rows, dcp_size, dcp_rank,
):  # fmt: skip
    # MlaDcpWindowVerify: the index list (built once a forward, reused by the
    # five layers) and the sparse MLA launch
    indices, _ = mla_window_sparse_indices(
        req_to_token=req_to_token, req_pool_indices=req_pool_indices,
        positions=positions, window_left=window, dcp_size=dcp_size,
        dcp_rank=dcp_rank, page_size=1, ring_rows_per_req=ring_rows, min_pos=min_pos,
    )  # fmt: skip
    return triton_sparse_mla_fwd(
        q_nope=q[..., :K31_DV], q_rope=q[..., K31_DV:], kv=kbuf,
        indices=indices.unsqueeze(1), sm_scale=K31_SCALE, d_v=K31_DV,
        return_lse=True, bf16_dot=True,
    )[0]  # fmt: skip


@marker.parametrize("rows", [5, 8], [8])
@marker.parametrize("window", [1024, 2048], [2048])
@marker.parametrize("batch", [1, 4, 16, 48], [1, 16, 48])
@marker.benchmark(
    "impl",
    ["packed", "packed_h2", "packed_h4", "packed_h8", "sparse_mla"],
    gate=["packed"],
)
def benchmark_k31_dcp(rows: int, window: int, batch: int, impl: str):
    """One draft layer's rank-local partials under DCP8 (96 heads, ring rows)."""
    kwargs = _k31_dcp_inputs(batch, window, rows)
    if impl == "sparse_mla":
        fn = _k31_dcp_stock
    else:
        tile_heads = int(impl[-1]) if impl[-1].isdigit() else None
        fn = lambda **kw: _k31_dcp_packed(**kw, tile_heads=tile_heads)  # noqa: E731
    return marker.do_bench(
        fn, input_kwargs=kwargs, graph_clone_kwargs=("q", "kbuf"), memory_output=None
    )


if __name__ == "__main__":
    benchmark.run()
    benchmark_metadata.run()
    benchmark_k31.run()
    benchmark_k31_dcp.run()
