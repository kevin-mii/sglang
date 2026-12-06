import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
from sglang.srt.environ import envs
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, MLATokenToKVPool
from sglang.srt.speculative.dflash_mla_ctx import MlaContextKV
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase, published_topology

# backend-specific: the DFLASH MLA context-KV writer serves the gfx950 monokernel draft
register_amd_ci(est_time=15, suite="base-b-test-1-gpu-small-amd-mi35x")

HIDDEN, Q_LORA, KV_LORA, ROPE = 256, 32, 512, 64
POOL_ROWS = 255


def _draft_attns(layers: int) -> list:
    rotary_emb = get_rope(
        ROPE, ROPE, 4096, 50000, is_neox_style=False, dtype=torch.bfloat16
    )
    attns = []
    for layer_id in range(layers):
        norm = RMSNorm(KV_LORA, eps=1e-5).cuda().to(torch.bfloat16)
        norm.weight.data.uniform_(0.5, 1.5)
        weight = (
            torch.randn(
                Q_LORA + KV_LORA + ROPE, HIDDEN, device="cuda", dtype=torch.bfloat16
            )
            * 0.02
        )
        attns.append(
            SimpleNamespace(
                kv_lora_rank=KV_LORA,
                qk_rope_head_dim=ROPE,
                q_lora_rank=Q_LORA,
                fused_qkv_a_proj_with_mqa=SimpleNamespace(weight=weight),
                kv_a_layernorm=norm,
                rotary_emb=rotary_emb.cuda(),
                attn_mqa=SimpleNamespace(layer_id=layer_id),
            )
        )
    return attns


def _fp8_cast_on_write_pool(layers: int, seed: int) -> MLATokenToKVPool:
    """The draft's fp8 MLA pool with the cast-on-write door, rows pre-filled."""
    with envs.SGLANG_OPT_ROCM_MLA_FP8_CAST_ON_WRITE.override(True):
        pool = MLATokenToKVPool(
            size=POOL_ROWS,
            page_size=1,
            dtype=fp8_dtype,
            kv_lora_rank=KV_LORA,
            qk_rope_head_dim=ROPE,
            layer_num=layers,
            device="cuda",
            enable_memory_saver=False,
        )
    gen = torch.Generator(device="cuda").manual_seed(seed)
    for buf in pool.kv_buffer:
        raw = buf.view(torch.uint8)
        raw.copy_(torch.randint_like(raw, 256, generator=gen))
    return pool


def _bytes(pool: MLATokenToKVPool) -> torch.Tensor:
    return torch.stack([buf.view(torch.uint8) for buf in pool.kv_buffer])


class TestMlaContextKV(CustomTestCase):
    def test_fused_context_kv_matches_per_layer_projection(self):
        """Stacking the layers must not mix one layer's kv_a rows, norm or RoPE into another's."""
        torch.manual_seed(0)
        hidden, q_lora, kv_lora, n = HIDDEN, Q_LORA, KV_LORA, 3
        attns = _draft_attns(layers=2)
        ctx = MlaContextKV(attns)
        rows = torch.randn(n, hidden, device="cuda", dtype=torch.bfloat16)
        positions = torch.randint(0, 4000, (n,), device="cuda")
        k_nope, k_pe = ctx.project_all(positions, rows)
        for i, attn in enumerate(attns):
            latent = F.linear(rows, attn.fused_qkv_a_proj_with_mqa.weight[q_lora:])
            want_nope = attn.kv_a_layernorm(latent[..., :kv_lora]).unsqueeze(1)
            want_pe = latent[..., kv_lora:].unsqueeze(1).contiguous()
            _, want_pe = attn.rotary_emb(positions, torch.empty_like(want_pe), want_pe)
            with self.subTest(layer=i):
                # one bf16 ulp: the GEMM's tiling and the norm's rounding order may differ
                torch.testing.assert_close(k_nope[i], want_nope, atol=1e-2, rtol=8e-3)
                torch.testing.assert_close(
                    k_pe[i], want_pe.view_as(k_pe[i]), atol=1e-2, rtol=8e-3
                )


@unittest.skipUnless(torch.version.hip, "the ROCm fp8 cast-on-write door")
class TestDraftFp8KVWrites(CustomTestCase):
    def test_one_launch_context_kv_write_matches_per_layer_writes(self):
        """With SGLANG_OPT_DFLASH_CTX_KV_FUSED_WRITE every layer's buffer holds
        the bytes of the per-layer masked writes: row b * W + j goes to
        cache_loc_2d[b, j] only while j < commit_lens[b] (none, some and all of
        a 7-wide row here), each layer reads its own k_pe rows through the
        [n, L, P] -> [L, n, P] view, and no other row changes."""
        torch.manual_seed(0)
        layers, bs, width = 3, 3, 7
        attns = _draft_attns(layers)
        n = bs * width
        hidden = torch.randn(n, HIDDEN, device="cuda", dtype=torch.bfloat16)
        positions = torch.randint(0, 4000, (n,), device="cuda")
        loc_2d = (1 + torch.randperm(POOL_ROWS, device="cuda")[:n]).view(bs, width)
        commit_lens = torch.tensor([0, 3, width], dtype=torch.int32, device="cuda")
        with published_topology():
            want_pool = _fp8_cast_on_write_pool(layers, seed=1)
            got_pool = _fp8_cast_on_write_pool(layers, seed=1)
            before = _bytes(want_pool).clone()
            MlaContextKV(attns).write(want_pool, positions, hidden, loc_2d, commit_lens)
            fused = MlaContextKV(attns)
            with envs.SGLANG_OPT_DFLASH_CTX_KV_FUSED_WRITE.override(True):
                fused.write(got_pool, positions, hidden, loc_2d, commit_lens)
        self.assertTrue(fused._fused_write_static, "the one-launch write was not taken")
        want = _bytes(want_pool)
        changed = (want != before).flatten(2).any(-1)
        committed = torch.zeros_like(changed[0])
        committed[torch.cat((loc_2d[1, :3], loc_2d[2]))] = True
        self.assertTrue(torch.equal(changed, committed.expand(layers, -1)))
        self.assertTrue(torch.equal(_bytes(got_pool), want))

    def test_combined_row_cast_on_write_matches_cast_then_index_put(self):
        """With SGLANG_OPT_ROCM_MLA_FP8_CAST_ON_WRITE_ROWS set_kv_buffer stores
        the bytes of the eager cast and index_put for combined [nope | rope]
        rows, slot 0 included (this door reserves no slot); a value past the fp8
        range saturates where the eager cast on ROCm writes NaN."""
        torch.manual_seed(0)
        fp8_max = torch.finfo(fp8_dtype).max
        loc = torch.tensor([0, 9, POOL_ROWS, 77, 3], device="cuda")
        rows = 3 * torch.randn(
            loc.numel(), 1, KV_LORA + ROPE, device="cuda", dtype=torch.bfloat16
        )
        rows[1, 0, :4] = torch.tensor([fp8_max, -fp8_max, 0.0, -0.0])
        rows[2, 0, ::5] = 1e4
        rows[2, 0, 1::5] = -1e4
        layer = SimpleNamespace(layer_id=1)
        with published_topology():
            want_pool = _fp8_cast_on_write_pool(2, seed=2)
            got_pool = _fp8_cast_on_write_pool(2, seed=2)
            want_pool.set_kv_buffer(
                layer,
                KVWriteLoc(loc, physical=True),
                rows.clamp(-fp8_max, fp8_max),
                None,
            )
            with envs.SGLANG_OPT_ROCM_MLA_FP8_CAST_ON_WRITE_ROWS.override(True):
                got_pool.set_kv_buffer(
                    layer, KVWriteLoc(loc, physical=True), rows, None
                )
        self.assertTrue(torch.equal(_bytes(got_pool), _bytes(want_pool)))


if __name__ == "__main__":
    unittest.main()
