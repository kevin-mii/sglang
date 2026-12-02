"""Kimi-K3's gfx950 A8W4 MoE must match AITER's A8W4 fused MoE."""

import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

# backend-specific: gfx950 HIP kernels on AITER's preshuffled MXFP4 weights.
register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")


def _gfx950():
    return (
        bool(torch.version.hip)
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    )


@unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
class TestK3A8W4MoeGfx950(CustomTestCase):
    def test_matches_aiter_a8w4(self):
        # K3.1's TP8 shard (hidden 3584, expert width 384, top-16) at its own expert
        # count: AITER only has tuned A8W4 kernels for it (other shapes fall back to a
        # CK path this image cannot build). Random bytes in the preshuffled layout
        # serve both sides alike.
        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe
        from aiter.ops.flydsl.moe_common import GateMode

        from sglang.kernels.ops.moe.k3_a8w4_gfx950 import k3_a8w4_moe
        from sglang.srt.utils.common import temp_set_env

        E, TOPK, K, I, N, T = 896, 16, 3584, 384, 3584, 128
        BETA, LBETA = 4.0, 25.0
        g = torch.Generator(device="cuda").manual_seed(2)
        u8 = dict(dtype=torch.uint8, device="cuda", generator=g)
        w13 = torch.randint(0, 256, (E, 2 * I, K // 2), **u8)
        w13s = torch.randint(118, 124, (E * 2 * I, K // 32), **u8)
        w2 = torch.randint(0, 256, (E, N, I // 2), **u8)
        w2s = torch.randint(118, 124, (E * N, (I // 32 + 7) // 8 * 8), **u8)
        x = torch.randn(T, K, device="cuda", generator=g).to(torch.bfloat16)
        wt, ids = torch.rand(T, E, device="cuda", generator=g).topk(TOPK, dim=1)
        ids, wt = (
            ids.to(torch.int32).contiguous(),
            (wt / wt.sum(1, keepdim=True)).contiguous(),
        )

        a13, a2 = w13.view(torch.float4_e2m1fn_x2), w2.view(torch.float4_e2m1fn_x2)
        a13.is_shuffled = True
        a2.is_shuffled = True
        # AITER picks MXFP8 activations for SiTUv2 from this env, read per call; bf16 stage-2 partials
        with temp_set_env(AITER_SITUV2_A8W4="1", AITER_OPUS_STAGE2_FP8="0"):
            ref = fused_moe(
                x,
                a13,
                a2,
                wt,
                ids,
                quant_type=QuantType.per_1x32,
                activation=ActivationType.Situv2,
                w1_scale=w13s,
                w2_scale=w2s,
                gate_mode=GateMode.INTERLEAVE.value,  # w13 is GU-interleaved (#49152)
                beta=BETA,
                linear_beta=LBETA,
            )
        # the output is a row-strided view, as the latent half of K3's [latent | shared]
        buf = torch.zeros(T, N + 64, dtype=torch.bfloat16, device="cuda")
        out = k3_a8w4_moe(
            x, ids, wt, w13, w13s, w2, w2s, beta=BETA, linear_beta=LBETA, out=buf[:, :N]
        )
        rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        # measured 3.2e-3 vs AITER's bf16-partials path on MI350X
        self.assertLess(rel, 2e-2, f"vs AITER A8W4: rel_l2={rel:.3e}")
        self.assertEqual(buf[:, N:].abs().max().item(), 0.0, "wrote past the view")

    def test_down_shuffled_scale_matches_natural(self):
        """_down(shuffled_scale=True) must match _down(shuffled_scale=False) bit-for-bit
        for every supported (block_m, inter_dim) combination."""
        from aiter.utility.fp4_utils import e8m0_shuffle

        from sglang.kernels.ops.moe.k3_a8w4_gfx950 import (
            _DOWN_SEG_BLOCKS,
            _Y_CHUNK_COLS,
            _down,
            _sort_routes,
        )

        E, TOPK, N, T = 32, 16, 1024, 64
        g = torch.Generator(device="cuda").manual_seed(11)
        u8 = dict(dtype=torch.uint8, device="cuda", generator=g)
        wt, ids = torch.rand(T, E, device="cuda", generator=g).topk(TOPK, dim=1)
        ids = ids.to(torch.int32).contiguous()
        wt = (wt / wt.sum(1, keepdim=True)).contiguous()

        for inter_dim in (384, 512):
            ig = inter_dim // 32
            ig_pad = (ig + 7) // 8 * 8
            w2 = torch.randint(0, 256, (E, N, inter_dim // 2), **u8)
            w2s = torch.randint(118, 124, (E * N, ig_pad), **u8)
            for block_m in (32, 64):
                sids, eids, nv = _sort_routes(
                    ids, wt, num_experts=E, hidden=N, block_m=block_m
                )
                rows = eids.shape[0] * block_m
                # Keep FP8 bytes below 0x7F so random inputs contain no NaN.
                inter = torch.randint(0, 120, (rows, inter_dim), **u8)
                inter_s = torch.randint(118, 124, (rows, ig), **u8)
                inter_s_pad = torch.full(
                    (rows, ig_pad), 127, dtype=torch.uint8, device="cuda"
                )
                inter_s_pad[:, :ig] = inter_s
                inter_s_shuf = e8m0_shuffle(inter_s_pad).contiguous()

                y_nat, pos_nat = _down(
                    inter,
                    inter_s,
                    w2,
                    w2s,
                    sids,
                    eids,
                    nv,
                    wt,
                    block_m=block_m,
                    seg_blocks=_DOWN_SEG_BLOCKS,
                    shuffled_scale=False,
                )
                y_shuf, pos_shuf = _down(
                    inter,
                    inter_s_shuf,
                    w2,
                    w2s,
                    sids,
                    eids,
                    nv,
                    wt,
                    block_m=block_m,
                    seg_blocks=_DOWN_SEG_BLOCKS,
                    shuffled_scale=True,
                )
                torch.testing.assert_close(pos_shuf, pos_nat, rtol=0, atol=0)
                # y is [N // _Y_CHUNK_COLS, rows, _Y_CHUNK_COLS]; select only live sorted rows via pos
                # and compare raw int16 bit patterns directly before reduction.
                y_nat_c = y_nat.view(N // _Y_CHUNK_COLS, rows, _Y_CHUNK_COLS).view(
                    torch.int16
                )
                y_shuf_c = y_shuf.view(N // _Y_CHUNK_COLS, rows, _Y_CHUNK_COLS).view(
                    torch.int16
                )
                live = pos_nat.to(torch.int64)
                self.assertTrue(torch.equal(y_shuf_c[:, live, :], y_nat_c[:, live, :]))

    def test_prefill_aiter_stage1_shuffled_scale(self):
        """Prefill sizes (>= 2048 tokens) must dispatch AITER's FlyDSL stage-1 with
        shuffled scales read by down_ws_kernel, honor a_mx without reading hidden_states,
        and fall back cleanly when K != N."""
        from unittest import mock

        from aiter import ActivationType, QuantType

        try:
            from aiter.fused_moe import (  # noqa: F401
                fused_moe,
                fused_moe_prepare_stage2,
            )
        except ImportError:
            self.skipTest("AITER build does not export fused_moe_prepare_stage2")
        from aiter.ops.flydsl.moe_common import GateMode

        from sglang.kernels.ops.moe import k3_a8w4_gfx950 as mod
        from sglang.srt.utils.common import temp_set_env

        E, TOPK, K, I, N = 896, 16, 3584, 384, 3584
        BETA, LBETA = 4.0, 25.0
        g = torch.Generator(device="cuda").manual_seed(7)
        u8 = dict(dtype=torch.uint8, device="cuda", generator=g)
        w13 = torch.randint(0, 256, (E, 2 * I, K // 2), **u8)
        w13s = torch.randint(118, 124, (E * 2 * I, K // 32), **u8)
        w2 = torch.randint(0, 256, (E, N, I // 2), **u8)
        w2s = torch.randint(118, 124, (E * N, (I // 32 + 7) // 8 * 8), **u8)
        a13, a2 = w13.view(torch.float4_e2m1fn_x2), w2.view(torch.float4_e2m1fn_x2)
        a13.is_shuffled = True
        a2.is_shuffled = True

        # T=2048 selects bm=64 (flydsl_moe1); T=4096 selects bm=32 (flydsl_mxmoe_g1).
        for T in (2048, 4096):
            x = torch.randn(T, K, device="cuda", generator=g).to(torch.bfloat16)
            wt, ids = torch.rand(T, E, device="cuda", generator=g).topk(TOPK, dim=1)
            ids = ids.to(torch.int32).contiguous()
            wt = (wt / wt.sum(1, keepdim=True)).contiguous()
            with temp_set_env(
                AITER_SITUV2_A8W4="1",
                AITER_SITUV2_A4W4="0",
                AITER_OPUS_STAGE2_FP8="0",
                AITER_FLYDSL_FORCE="1",
            ):
                ref = fused_moe(
                    x,
                    a13,
                    a2,
                    wt,
                    ids,
                    quant_type=QuantType.per_1x32,
                    activation=ActivationType.Situv2,
                    w1_scale=w13s,
                    w2_scale=w2s,
                    gate_mode=GateMode.INTERLEAVE.value,
                    beta=BETA,
                    linear_beta=LBETA,
                )
                buf = torch.zeros(T, N + 64, dtype=torch.bfloat16, device="cuda")
                with mock.patch.object(mod, "_down", wraps=mod._down) as spy_down:
                    out = mod.k3_a8w4_moe(
                        x,
                        ids,
                        wt,
                        w13,
                        w13s,
                        w2,
                        w2s,
                        beta=BETA,
                        linear_beta=LBETA,
                        out=buf[:, :N],
                    )
                    self.assertTrue(
                        spy_down.call_args.kwargs["shuffled_scale"],
                        f"T={T}: expected shuffled_scale=True fast path",
                    )
                rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
                self.assertLess(rel, 2e-2, f"T={T} bf16: rel_l2={rel:.3e}")
                self.assertEqual(buf[:, N:].abs().max().item(), 0.0)

                a_mx = mod.quant_mxfp8(x)
                # Pass zeros as hidden_states so ignoring a_mx fails parity.
                dummy_x = torch.zeros_like(x)
                with mock.patch.object(mod, "_down", wraps=mod._down) as spy_down:
                    out_amx = mod.k3_a8w4_moe(
                        dummy_x,
                        ids,
                        wt,
                        w13,
                        w13s,
                        w2,
                        w2s,
                        beta=BETA,
                        linear_beta=LBETA,
                        a_mx=a_mx,
                    )
                    self.assertTrue(spy_down.call_args.kwargs["shuffled_scale"])
                rel_amx = (
                    (out_amx.float() - ref.float()).norm() / ref.float().norm()
                ).item()
                self.assertLess(rel_amx, 2e-2, f"T={T} a_mx: rel_l2={rel_amx:.3e}")

                if T == 2048:
                    # K != N must fall back cleanly to gateup_kernel without raising.
                    w2_rect = w2[:, :3072, :].contiguous()
                    w2s_rect = (
                        w2s.view(E, N, -1)[:, :3072, :].contiguous().view(E * 3072, -1)
                    )
                    with mock.patch.object(mod, "_down", wraps=mod._down) as spy_down:
                        out_rect = mod.k3_a8w4_moe(
                            x,
                            ids,
                            wt,
                            w13,
                            w13s,
                            w2_rect,
                            w2s_rect,
                            beta=BETA,
                            linear_beta=LBETA,
                        )
                        self.assertFalse(spy_down.call_args.kwargs["shuffled_scale"])
                    self.assertEqual(tuple(out_rect.shape), (T, 3072))


if __name__ == "__main__":
    unittest.main()
