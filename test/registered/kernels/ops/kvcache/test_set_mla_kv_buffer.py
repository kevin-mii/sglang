import sys

import pytest
import torch

from sglang.kernels.jit.utils import get_ci_test_range
from sglang.kernels.ops.kvcache.mla_buffer import (
    _set_mla_kv_buffer_impl,
    set_mla_kv_buffer_naive,
    set_mla_kv_buffer_triton,
    set_mla_kv_buffer_triton_fp8_quant,
    set_mla_kv_scale_buffer_triton,
)
from sglang.kernels.ops.kvcache.paged_rows import paged_layout
from sglang.kernels.ops.kvcache.set_mla_kv_buffer import (
    can_use_set_mla_kv_buffer,
    set_mla_kv_buffer,
)
from sglang.kernels.ops.quantization.dsa_quant_k_cache import (
    quantize_k_cache_separate,
    quantize_k_cache_store,
)
from sglang.kernels.ops.quantization.fp8_kernel import saturate_to_fp8_range
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

DEVICE = "cuda"
CACHE_SIZE = 4096
TRITON_NOPE_DIM = 128
TRITON_ROPE_DIM = 64
CUDA_TMA_ONLY = pytest.mark.skipif(
    torch.version.hip is not None,
    reason="The TMA bulk-store kernel requires CUDA SM90+",
)

# (nope_dim, rope_dim) pairs: standard MLA, MLA scale buffer, FP8 nope-extended layout.
SHAPES = get_ci_test_range(
    [(512, 64), (512, 32), (256, 64), (128, 64), (528, 64)],
    [(512, 64), (528, 64)],
)
BATCH_SIZES = get_ci_test_range([1, 7, 64, 257, 1024], [1, 64, 1024])


def _ref(kv_buffer, loc, cache_k_nope, cache_k_rope):
    nope_dim = cache_k_nope.shape[-1]
    n_loc = loc.shape[0]
    src_nope = cache_k_nope.reshape(n_loc, -1)
    src_rope = cache_k_rope.reshape(n_loc, -1)
    kv_view = kv_buffer.view(kv_buffer.shape[0], -1)
    kv_view[loc.long(), :nope_dim] = src_nope
    kv_view[loc.long(), nope_dim : nope_dim + src_rope.shape[-1]] = src_rope


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@CUDA_TMA_ONLY
def test_set_mla_kv_buffer_correctness(dtype, shape, batch_size):
    nope_dim, rope_dim = shape
    total_dim = nope_dim + rope_dim

    cache_k_nope = torch.randn((batch_size, 1, nope_dim), dtype=dtype, device=DEVICE)
    cache_k_rope = torch.randn((batch_size, 1, rope_dim), dtype=dtype, device=DEVICE)
    kv_buffer = torch.randn((CACHE_SIZE, 1, total_dim), dtype=dtype, device=DEVICE)
    kv_ref = kv_buffer.clone()

    loc = torch.randperm(CACHE_SIZE - 1, device=DEVICE)[:batch_size] + 1

    set_mla_kv_buffer(kv_buffer, loc, cache_k_nope, cache_k_rope)
    _ref(kv_ref, loc, cache_k_nope, cache_k_rope)

    assert torch.equal(kv_buffer, kv_ref)


@pytest.mark.parametrize("loc_dtype", [torch.int32, torch.int64])
@CUDA_TMA_ONLY
def test_set_mla_kv_buffer_loc_dtypes(loc_dtype):
    nope_dim, rope_dim = 512, 64
    batch_size = 128
    dtype = torch.bfloat16

    cache_k_nope = torch.randn((batch_size, 1, nope_dim), dtype=dtype, device=DEVICE)
    cache_k_rope = torch.randn((batch_size, 1, rope_dim), dtype=dtype, device=DEVICE)
    kv_buffer = torch.randn(
        (CACHE_SIZE, 1, nope_dim + rope_dim), dtype=dtype, device=DEVICE
    )
    kv_ref = kv_buffer.clone()

    loc = (torch.randperm(CACHE_SIZE - 1, device=DEVICE)[:batch_size] + 1).to(loc_dtype)

    set_mla_kv_buffer(kv_buffer, loc, cache_k_nope, cache_k_rope)
    _ref(kv_ref, loc, cache_k_nope, cache_k_rope)

    assert torch.equal(kv_buffer, kv_ref)


@CUDA_TMA_ONLY
def test_set_mla_kv_buffer_uint8_byte_layout():
    """FP8 DSA byte-layout: cache_k_nope is uint8 with [fp8(512) | scales(16)] = 528,
    cache_k_rope is uint8 [128]; total payload = 656 bytes."""
    nope_bytes, rope_bytes = 528, 128
    batch_size = 64
    dtype = torch.uint8

    cache_k_nope = torch.randint(
        0, 256, (batch_size, 1, nope_bytes), dtype=dtype, device=DEVICE
    )
    cache_k_rope = torch.randint(
        0, 256, (batch_size, 1, rope_bytes), dtype=dtype, device=DEVICE
    )
    kv_buffer = torch.randint(
        0, 256, (CACHE_SIZE, 1, nope_bytes + rope_bytes), dtype=dtype, device=DEVICE
    )
    kv_ref = kv_buffer.clone()

    loc = torch.randperm(CACHE_SIZE - 1, device=DEVICE)[:batch_size] + 1

    set_mla_kv_buffer(kv_buffer, loc, cache_k_nope, cache_k_rope)
    _ref(kv_ref, loc, cache_k_nope, cache_k_rope)

    assert torch.equal(kv_buffer, kv_ref)


@CUDA_TMA_ONLY
def test_set_mla_kv_buffer_empty_loc():
    nope_dim, rope_dim = 512, 64
    dtype = torch.bfloat16
    cache_k_nope = torch.empty((0, 1, nope_dim), dtype=dtype, device=DEVICE)
    cache_k_rope = torch.empty((0, 1, rope_dim), dtype=dtype, device=DEVICE)
    kv_buffer = torch.randn(
        (CACHE_SIZE, 1, nope_dim + rope_dim), dtype=dtype, device=DEVICE
    )
    kv_before = kv_buffer.clone()

    loc = torch.empty((0,), dtype=torch.int64, device=DEVICE)
    set_mla_kv_buffer(kv_buffer, loc, cache_k_nope, cache_k_rope)

    assert torch.equal(kv_buffer, kv_before)


@pytest.mark.parametrize("loc_dtype", [torch.int32, torch.int64])
@CUDA_TMA_ONLY
def test_set_mla_kv_buffer_reserved_skip_index(loc_dtype):
    nope_dim, rope_dim = 512, 64
    dtype = torch.bfloat16
    cache_k_nope = torch.randn((4, 1, nope_dim), dtype=dtype, device=DEVICE)
    cache_k_rope = torch.randn((4, 1, rope_dim), dtype=dtype, device=DEVICE)
    cache_k_nope[[0, 2]] = torch.nan
    cache_k_rope[[0, 2]] = torch.nan
    kv_buffer = torch.randn(
        (CACHE_SIZE, 1, nope_dim + rope_dim), dtype=dtype, device=DEVICE
    )
    reserved_before = kv_buffer[0].clone()
    loc = torch.tensor([0, 7, 0, 9], dtype=loc_dtype, device=DEVICE)

    set_mla_kv_buffer(kv_buffer, loc, cache_k_nope, cache_k_rope)

    torch.testing.assert_close(kv_buffer[0], reserved_before, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        kv_buffer[7, 0, :nope_dim], cache_k_nope[1, 0], rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        kv_buffer[7, 0, nope_dim:], cache_k_rope[1, 0], rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        kv_buffer[9, 0, :nope_dim], cache_k_nope[3, 0], rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        kv_buffer[9, 0, nope_dim:], cache_k_rope[3, 0], rtol=0.0, atol=0.0
    )


@CUDA_TMA_ONLY
def test_set_mla_kv_buffer_zero_index_can_be_written_when_skip_disabled():
    nope_dim, rope_dim = 512, 64
    dtype = torch.bfloat16
    cache_k_nope = torch.randn((1, 1, nope_dim), dtype=dtype, device=DEVICE)
    cache_k_rope = torch.randn((1, 1, rope_dim), dtype=dtype, device=DEVICE)
    kv_buffer = torch.randn(
        (CACHE_SIZE, 1, nope_dim + rope_dim), dtype=dtype, device=DEVICE
    )
    loc = torch.zeros(1, dtype=torch.int64, device=DEVICE)

    set_mla_kv_buffer(
        kv_buffer,
        loc,
        cache_k_nope,
        cache_k_rope,
        reserved_skip_index=-1,
    )

    torch.testing.assert_close(
        kv_buffer[0, 0, :nope_dim], cache_k_nope[0, 0], rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        kv_buffer[0, 0, nope_dim:], cache_k_rope[0, 0], rtol=0.0, atol=0.0
    )


@pytest.mark.parametrize("rope_dim", [TRITON_ROPE_DIM, 0])
@pytest.mark.parametrize("loc_dtype", [torch.int32, torch.int64])
def test_set_mla_kv_buffer_triton_reserved_skip_index(loc_dtype, rope_dim):
    dtype = torch.bfloat16
    cache_k_nope = torch.randn((4, 1, TRITON_NOPE_DIM), dtype=dtype, device=DEVICE)
    cache_k_rope = torch.randn((4, 1, rope_dim), dtype=dtype, device=DEVICE)
    cache_k_nope[[0, 2]] = torch.nan
    cache_k_rope[[0, 2]] = torch.nan
    kv_buffer = torch.randn(
        (CACHE_SIZE, 1, TRITON_NOPE_DIM + rope_dim),
        dtype=dtype,
        device=DEVICE,
    )
    reserved_before = kv_buffer[0].clone()
    loc = torch.tensor([0, 7, 0, 9], dtype=loc_dtype, device=DEVICE)

    set_mla_kv_buffer_triton(kv_buffer, loc, cache_k_nope, cache_k_rope)

    torch.testing.assert_close(kv_buffer[0], reserved_before, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        kv_buffer[7, 0],
        torch.cat((cache_k_nope[1, 0], cache_k_rope[1, 0])),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        kv_buffer[9, 0],
        torch.cat((cache_k_nope[3, 0], cache_k_rope[3, 0])),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("rope_dim", [TRITON_ROPE_DIM, 0])
def test_set_mla_kv_buffer_triton_zero_index_can_be_written_when_skip_disabled(
    rope_dim,
):
    dtype = torch.bfloat16
    cache_k_nope = torch.randn((1, 1, TRITON_NOPE_DIM), dtype=dtype, device=DEVICE)
    cache_k_rope = torch.randn((1, 1, rope_dim), dtype=dtype, device=DEVICE)
    kv_buffer = torch.randn(
        (CACHE_SIZE, 1, TRITON_NOPE_DIM + rope_dim),
        dtype=dtype,
        device=DEVICE,
    )
    loc = torch.zeros(1, dtype=torch.int64, device=DEVICE)

    set_mla_kv_buffer_triton(
        kv_buffer,
        loc,
        cache_k_nope,
        cache_k_rope,
        reserved_skip_index=-1,
    )

    torch.testing.assert_close(
        kv_buffer[0, 0],
        torch.cat((cache_k_nope[0, 0], cache_k_rope[0, 0])),
        rtol=0.0,
        atol=0.0,
    )


def test_set_mla_kv_buffer_triton_fp8_quant_reserved_skip_index():
    fp8_dtype = torch.float8_e4m3fnuz if torch.version.hip else torch.float8_e4m3fn
    cache_k_nope = torch.randn(
        (4, 1, TRITON_NOPE_DIM), dtype=torch.bfloat16, device=DEVICE
    )
    cache_k_rope = torch.randn(
        (4, 1, TRITON_ROPE_DIM), dtype=torch.bfloat16, device=DEVICE
    )
    cache_k_nope[[0, 2]] = torch.nan
    cache_k_rope[[0, 2]] = torch.nan
    kv_buffer = torch.randint(
        0,
        256,
        (CACHE_SIZE, 1, TRITON_NOPE_DIM + TRITON_ROPE_DIM),
        dtype=torch.uint8,
        device=DEVICE,
    )
    reserved_before = kv_buffer[0].clone()
    loc = torch.tensor([0, 7, 0, 9], dtype=torch.int64, device=DEVICE)

    set_mla_kv_buffer_triton_fp8_quant(
        kv_buffer,
        loc,
        cache_k_nope,
        cache_k_rope,
        fp8_dtype,
    )

    torch.testing.assert_close(kv_buffer[0], reserved_before, rtol=0.0, atol=0.0)
    expected = torch.cat((cache_k_nope[1, 0], cache_k_rope[1, 0])).to(fp8_dtype)
    torch.testing.assert_close(
        kv_buffer[7, 0], expected.view(torch.uint8), rtol=0.0, atol=0.0
    )


@pytest.mark.parametrize("dcp_rank", range(4))
def test_set_mla_kv_buffer_triton_fp8_quant_dcp_owner_rows(dcp_rank):
    dcp_world_size = 4
    fp8_dtype = torch.float8_e4m3fnuz if torch.version.hip else torch.float8_e4m3fn
    # DCP-widened locs: every residue, the reserved slot 0 (owned by rank 0),
    # and the last widened slot.
    loc = torch.tensor(
        [0, 1, 2, 3, 4, 7, 9, 14, 4 * CACHE_SIZE - 1],
        dtype=torch.int64,
        device=DEVICE,
    )
    cache_k_nope = torch.randn(
        (loc.numel(), 1, TRITON_NOPE_DIM), dtype=torch.bfloat16, device=DEVICE
    )
    cache_k_rope = torch.randn(
        (loc.numel(), 1, TRITON_ROPE_DIM), dtype=torch.bfloat16, device=DEVICE
    )
    kv_buffer = torch.randint(
        0,
        256,
        (CACHE_SIZE, 1, TRITON_NOPE_DIM + TRITON_ROPE_DIM),
        dtype=torch.uint8,
        device=DEVICE,
    )
    expected = kv_buffer.clone()
    owned = (loc % dcp_world_size == dcp_rank) & (loc != 0)
    rows = torch.cat((cache_k_nope[:, 0], cache_k_rope[:, 0]), dim=-1)
    expected[loc[owned] // dcp_world_size, 0] = (
        rows[owned].to(fp8_dtype).view(torch.uint8)
    )

    set_mla_kv_buffer_triton_fp8_quant(
        kv_buffer,
        loc,
        cache_k_nope,
        cache_k_rope,
        fp8_dtype,
        dcp_world_size=dcp_world_size,
        dcp_rank=dcp_rank,
    )

    torch.testing.assert_close(kv_buffer, expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    "fp8_dtype", [torch.float8_e4m3fn, torch.float8_e4m3fnuz], ids=["fn", "fnuz"]
)
def test_set_mla_kv_buffer_triton_fp8_quant_saturates_out_of_range(fp8_dtype):
    """The in-kernel BF16 -> FP8 cast is torch's on every in-range value (rounding
    ties and subnormals included) and saturates past the range, where torch's eager
    cast on ROCm writes NaN (0x7F for e4m3fn, 0x80 for e4m3fnuz). Infinity saturates
    too for e4m3fn; for e4m3fnuz the kernel writes NaN."""
    edge = [448.0, 464.0, 480.0, 496.0, 1e3, 6e4, 3e38, 240.0, 0.0, 1e-3, 2e-3, 1e-4]
    edge += [1.0625, 1.1875, 15.5, 0.0146484375]
    values = torch.tensor(
        [float("inf"), -float("inf")] + edge + [-v for v in edge], dtype=torch.bfloat16
    )
    wide = torch.randn(4096, dtype=torch.bfloat16) * 300
    values = torch.cat((values, wide)).to(DEVICE)
    n = (values.numel() + TRITON_NOPE_DIM + TRITON_ROPE_DIM - 1) // (
        TRITON_NOPE_DIM + TRITON_ROPE_DIM
    )
    rows = torch.zeros(
        n, TRITON_NOPE_DIM + TRITON_ROPE_DIM, dtype=torch.bfloat16, device=DEVICE
    )
    rows.view(-1)[: values.numel()] = values
    cache_k_nope = rows[:, None, :TRITON_NOPE_DIM].contiguous()
    cache_k_rope = rows[:, None, TRITON_NOPE_DIM:].contiguous()
    kv_buffer = torch.zeros(
        (CACHE_SIZE, 1, TRITON_NOPE_DIM + TRITON_ROPE_DIM),
        dtype=torch.uint8,
        device=DEVICE,
    )
    loc = torch.arange(1, n + 1, dtype=torch.int64, device=DEVICE)

    set_mla_kv_buffer_triton_fp8_quant(
        kv_buffer, loc, cache_k_nope, cache_k_rope, fp8_dtype
    )

    got = kv_buffer[1 : n + 1, 0]
    expected = saturate_to_fp8_range(rows, fp8_dtype).to(fp8_dtype).view(torch.uint8)
    if fp8_dtype == torch.float8_e4m3fnuz:
        expected[0, :2] = 0x80
    mismatch = (got != expected).nonzero()
    assert mismatch.numel() == 0, [
        (float(rows[i, j]), int(got[i, j]), int(expected[i, j]))
        for i, j in mismatch[:16].tolist()
    ]


def test_set_mla_kv_scale_buffer_triton_reserved_skip_index():
    cache_k_nope = torch.randn((4, 1, 16), dtype=torch.float32, device=DEVICE)
    cache_k_rope = torch.randn((4, 1, 4), dtype=torch.float32, device=DEVICE)
    cache_k_nope[[0, 2]] = torch.nan
    cache_k_rope[[0, 2]] = torch.nan
    kv_buffer = torch.randn((CACHE_SIZE, 1, 20), dtype=torch.float32, device=DEVICE)
    reserved_before = kv_buffer[0].clone()
    loc = torch.tensor([0, 7, 0, 9], dtype=torch.int64, device=DEVICE)

    set_mla_kv_scale_buffer_triton(
        kv_buffer,
        loc,
        cache_k_nope,
        cache_k_rope,
    )

    torch.testing.assert_close(kv_buffer[0], reserved_before, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        kv_buffer[7, 0],
        torch.cat((cache_k_nope[1, 0], cache_k_rope[1, 0])),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("rope_dim", [TRITON_ROPE_DIM, 0])
def test_set_mla_kv_buffer_naive_matches_triton(rope_dim):
    """The torch-native scatter backs supports_triton=False platforms.

    It is never exercised on a Triton-capable device, so only an equivalence
    check keeps it from drifting: a loc layout change that updates the kernel
    and not the fallback would otherwise corrupt KV on those platforms alone.
    """
    dtype = torch.bfloat16
    n_loc = 6
    cache_k_nope = torch.randn((n_loc, 1, TRITON_NOPE_DIM), dtype=dtype, device=DEVICE)
    cache_k_rope = torch.randn((n_loc, 1, rope_dim), dtype=dtype, device=DEVICE)
    # Index 0 is the default reserved skip slot. Locs stay distinct: a repeated
    # loc races in both paths, so the winner is not defined to compare.
    loc = torch.tensor([0, 7, 3, 9, 5, 11], dtype=torch.int64, device=DEVICE)

    shape = (CACHE_SIZE, 1, TRITON_NOPE_DIM + rope_dim)
    reference = torch.randn(shape, dtype=dtype, device=DEVICE)
    from_naive = reference.clone()

    set_mla_kv_buffer_triton(reference, loc, cache_k_nope, cache_k_rope)
    set_mla_kv_buffer_naive(
        from_naive,
        loc,
        cache_k_nope,
        cache_k_rope,
        reserved_skip_index=0,
        dcp_world_size=1,
        dcp_rank=0,
    )

    torch.testing.assert_close(from_naive, reference, rtol=0.0, atol=0.0)


@CUDA_TMA_ONLY
def test_can_use_set_mla_kv_buffer():
    assert can_use_set_mla_kv_buffer(1024, 128)  # bf16 (512,64)
    assert can_use_set_mla_kv_buffer(528, 128)  # fp8 byte layout
    assert not can_use_set_mla_kv_buffer(13, 8)  # not multiple of 4


def _latent_rows(n, rope_dim, seed):
    """k_nope / k_rope as the strided [n, 1, d] slices of one latent GEMM output."""
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    latent = 3 * torch.randn(n, 512 + rope_dim + 32, device=DEVICE, generator=gen)
    latent = latent.bfloat16()
    latent[1, :128] = 0  # an all-zero tile: the scale floor
    return latent[:, :512].unsqueeze(1), latent[:, 512 : 512 + rope_dim].unsqueeze(1)


# The pool takes the one-launch store on ROCm only (MLATokenToKVPool._write_mla_kv_buffer).
@pytest.mark.skipif(torch.version.hip is None, reason="ROCm only")
class TestQuantizeKCacheStore(CustomTestCase):
    def test_dcp_sharded_rows_match_quantize_then_scatter(self):
        """Each rank's buffer is byte-identical to quantize_k_cache_separate
        followed by the DCP-sharded scatter: a widened loc is written by rank
        loc % world at row loc // world, and loc 0 (graph padding) by nobody.
        Rank 5 owns loc 5, which is row 0; rank 0 owns the reserved loc 0."""
        world, rows, n = 8, 512, 37
        gen = torch.Generator(device=DEVICE).manual_seed(0)
        # every residue's first slot and the last widened slot, random slots,
        # then three graph-padding rows
        edge = torch.arange(1, world + 1, device=DEVICE)
        edge = torch.cat((edge, edge.new_tensor([rows * world - 1])))
        rand = torch.randperm(rows * world, device=DEVICE, generator=gen)
        rand = rand[(rand != 0) & ~torch.isin(rand, edge)][: n - edge.numel()]
        loc = torch.cat((edge, rand, rand.new_zeros(3)))
        for rope_dim, ue8m0, rank in ((64, True, 0), (64, False, 5), (0, True, 7)):
            with self.subTest(rope_dim=rope_dim, ue8m0=ue8m0, rank=rank):
                k_nope, k_rope = _latent_rows(n + 3, rope_dim, seed=rank)
                want = torch.randint(
                    0,
                    256,
                    (rows, 1, 528 + 2 * rope_dim),
                    dtype=torch.uint8,
                    device=DEVICE,
                    generator=gen,
                )
                before = want.clone()
                got = want.clone()
                nope_q, rope_q = quantize_k_cache_separate(
                    k_nope, k_rope, scale_ue8m0=ue8m0
                )
                if rope_dim:
                    _set_mla_kv_buffer_impl(
                        want,
                        loc,
                        nope_q,
                        rope_q,
                        reserved_skip_index=0,
                        dcp_world_size=world,
                        dcp_rank=rank,
                    )
                else:
                    # the no-RoPE scatter kernel has no owner rule; apply it here
                    owned = (loc % world == rank) & (loc != 0)
                    want[loc[owned] // world, 0] = nope_q.reshape(n + 3, -1)[owned]
                quantize_k_cache_store(
                    got,
                    loc,
                    k_nope,
                    k_rope,
                    scale_ue8m0=ue8m0,
                    dcp_world_size=world,
                    dcp_rank=rank,
                )
                self.assertFalse(
                    torch.equal(want, before), "the reference stored nothing"
                )
                self.assertTrue(torch.equal(got, want))

    def test_paged_rows_match_flat_rows(self):
        """On a buffer whose 64-row pages lie a page entry apart, token t's row
        goes to page t // 64, row t % 64, with the bytes a flat buffer gets, and
        the bytes between pages are not touched."""
        pages, page_size, row = 3, 64, 656
        page_stride = page_size * row + 1024
        gen = torch.Generator(device=DEVICE).manual_seed(1)
        backing = torch.randint(
            0,
            256,
            (pages * page_stride,),
            dtype=torch.uint8,
            device=DEVICE,
            generator=gen,
        )
        want_backing = backing.clone()

        def paged(storage):
            return storage.as_strided(
                (pages, page_size, 1, row), (page_stride, row, row, 1)
            )

        self.assertEqual(paged_layout(paged(backing)), (page_size, page_stride, row))
        # both sides of each page boundary, the last row, and a skipped padding row
        loc = torch.tensor(
            [63, 64, 65, 127, 128, 1, pages * page_size - 1, 0, 90],
            dtype=torch.int64,
            device=DEVICE,
        )
        k_nope, k_rope = _latent_rows(loc.numel(), 64, seed=2)
        flat = paged(backing).reshape(pages * page_size, 1, row).clone()
        nope_q, rope_q = quantize_k_cache_separate(k_nope, k_rope, scale_ue8m0=True)
        set_mla_kv_buffer_triton(flat, loc, nope_q, rope_q)
        paged(want_backing).copy_(flat.view(pages, page_size, 1, row))

        quantize_k_cache_store(paged(backing), loc, k_nope, k_rope, scale_ue8m0=True)
        self.assertTrue(torch.equal(backing, want_backing))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
