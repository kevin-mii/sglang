"""Rung 1 verification for ROCm gfx950 K3.1 in-tree FlyDSL drop-in bridge."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.kernels.ops.rocm_k31_flydsl import (
    k31_flydsl_available,
    k31_flydsl_fp4_prefill_score,
    k31_flydsl_kda_prefill,
    k31_flydsl_router_top16,
    k31_flydsl_sparse_mla_decode,
)
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

DEVICE = torch.device("cuda")


@unittest.skipUnless(
    k31_flydsl_available(), "Requires gfx950 with kimi_k3_flydsl installed"
)
class TestRocmK31FlydslBridge(unittest.TestCase):
    def test_1_router_top16_bitwise_and_graph(self):
        from sglang.kernels.ops.moe import moe_route_radix4

        g = torch.Generator(device=DEVICE).manual_seed(11)
        for m in (5, 48, 240):
            logits = torch.randn(
                m, 896, dtype=torch.float32, device=DEVICE, generator=g
            )
            bias = (
                torch.randn(896, dtype=torch.float32, device=DEVICE, generator=g) * 0.1
            )
            ref_w, ref_i = moe_route_radix4.route_radix4(logits, bias, 16, True, 2.5)
            got_w, got_i = k31_flydsl_router_top16(logits, bias, 16, 1, 1, True, 2.5)
            self.assertTrue(torch.equal(got_i, ref_i), f"IDs mismatch at M={m}")
            self.assertLess((got_w - ref_w).abs().max().item(), 1e-6)

            # HIP-graph capture + NaN/sentinel-poisoned replay
            gw = torch.empty_like(got_w)
            gi = torch.empty_like(got_i)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                w2, i2 = k31_flydsl_router_top16(logits, bias, 16, 1, 1, True, 2.5)
                gw.copy_(w2)
                gi.copy_(i2)
            gw.fill_(float("nan"))
            gi.fill_(-999)
            graph.replay()
            torch.cuda.synchronize()
            self.assertEqual(torch.isnan(gw).sum().item(), 0)
            self.assertTrue(torch.equal(gi, got_i))
            self.assertTrue(torch.equal(gw, got_w))

    def test_2_sparse_mla_decode_variable_lengths_and_graph(self):
        from sglang.kernels.ops.kimi_k3_flydsl.attention.fp8_sparse_mla_decode_dcp8_h96_kv512_top2048.reference import (
            reference as mla_ref,
        )

        g = torch.Generator(device=DEVICE).manual_seed(22)
        n_slots = 4096
        kv = torch.empty(n_slots, 656, dtype=torch.uint8, device=DEVICE)
        lat = (
            (torch.randn(n_slots, 512, device=DEVICE, generator=g) * 1.2)
            .clamp(-200, 200)
            .to(torch.float8_e4m3fn)
        )
        kv[:, :512].copy_(lat.view(torch.uint8))
        sc = torch.pow(
            2.0, torch.randint(-4, 2, (n_slots, 4), device=DEVICE, generator=g).float()
        )
        kv[:, 512:528].copy_(sc.view(torch.uint8))
        rope = (
            torch.randn(n_slots, 64, dtype=torch.bfloat16, device=DEVICE, generator=g)
            * 0.5
        )
        kv[:, 528:].copy_(rope.view(torch.uint8))
        kv_3d = kv.view(n_slots, 1, 656)

        for rows in (10, 64, 160):
            # Test contiguous zero-copy q_nope/q_rope slice + variable lengths including 0
            q_full = (
                torch.randn(
                    rows, 96, 576, dtype=torch.bfloat16, device=DEVICE, generator=g
                )
                * 0.4
            )
            q_nope = q_full[..., :512]
            q_rope = q_full[..., 512:]
            width = 300
            table = torch.randint(
                0, n_slots, (rows, width), dtype=torch.int32, device=DEVICE, generator=g
            )
            lens = torch.randint(
                1, 280, (rows,), dtype=torch.int32, device=DEVICE, generator=g
            )
            lens[-1] = 0  # padded zero-length row!

            sm_scale = 192**-0.5
            got_o, got_lse = k31_flydsl_sparse_mla_decode(
                q_nope, q_rope, kv_3d, table, lens, sm_scale, 512
            )
            # Build exact reference CSR
            indptr = torch.zeros(rows + 1, dtype=torch.int32, device=DEVICE)
            indptr[1:] = torch.cumsum(lens, 0)
            slots = torch.cat([table[r, : int(lens[r])] for r in range(rows)])
            ref_o, ref_lse = mla_ref(q_full, kv, indptr, slots, sm_scale)

            # Non-empty rows
            valid = lens > 0
            cos = (
                F.cosine_similarity(got_o[valid].float(), ref_o[valid].float(), dim=-1)
                .min()
                .item()
            )
            self.assertGreater(cos, 0.9999)
            self.assertLess((got_lse[valid] - ref_lse[valid]).abs().max().item(), 1e-3)
            # Zero-length row produces 0 output and -inf LSE
            self.assertEqual(got_o[-1].float().abs().sum().item(), 0.0)

            # HIP graph capture + NaN-poisoned replay
            go = torch.empty_like(got_o)
            gl = torch.empty_like(got_lse)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                o2, l2 = k31_flydsl_sparse_mla_decode(
                    q_nope, q_rope, kv_3d, table, lens, sm_scale, 512
                )
                go.copy_(o2)
                gl.copy_(l2)
            go.fill_(float("nan"))
            gl.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            self.assertEqual(torch.isnan(go).sum().item(), 0)
            self.assertTrue(
                torch.equal(go.view(torch.uint16), got_o.view(torch.uint16))
            )
            self.assertTrue(
                torch.equal(gl.view(torch.uint32), got_lse.view(torch.uint32))
            )

    def test_3_fp4_prefill_score_exact_and_nonaligned_fallback(self):
        from sglang.kernels.ops.attention.dsa import fp4_index_hip

        g = torch.Generator(device=DEVICE).manual_seed(33)
        rows = 64
        pages = 32
        num_keys = pages * 64
        q_bf16 = (
            torch.randn(rows, 32, 128, dtype=torch.bfloat16, device=DEVICE, generator=g)
            * 0.5
        )
        gate = (
            torch.randn(rows, 32, dtype=torch.bfloat16, device=DEVICE, generator=g)
            * 0.5
        )
        q_fp4, w = fp4_index_hip.indexer_q_fp4_head_gate(
            q_bf16, gate, 1.0, weights_dtype=torch.bfloat16
        )
        w = w.squeeze(-1).contiguous()
        kp = torch.randint(
            0, 256, (pages, 4096), dtype=torch.uint8, device=DEVICE, generator=g
        )
        ks_t = torch.randint(
            122, 129, (pages, 256), dtype=torch.uint8, device=DEVICE, generator=g
        )
        keys = fp4_index_hip.Fp4IndexKeys(kp, ks_t, num_keys)
        ks = torch.zeros(rows, dtype=torch.int32, device=DEVICE)
        ke = torch.arange(
            num_keys - rows + 1, num_keys + 1, dtype=torch.int32, device=DEVICE
        )

        got = k31_flydsl_fp4_prefill_score(q_fp4, w, 128**-0.5, keys, ks, ke)
        self.assertIsNotNone(got)
        # Non-aligned keys must cleanly return None (fall back to AITER)
        keys_unaligned = fp4_index_hip.Fp4IndexKeys(kp, ks_t, num_keys - 5)
        self.assertIsNone(
            k31_flydsl_fp4_prefill_score(q_fp4, w, 128**-0.5, keys_unaligned, ks, ke)
        )

        from sglang.kernels.ops.kimi_k3_flydsl.indexer.mxfp4_prefill_score_d128_h32.reference import (
            reference_logits,
        )

        ref = reference_logits(
            q_fp4.payload[:8],
            q_fp4.scale[:8],
            w[:8],
            kp.view(pages, 1, 4, 64, 16),
            ks_t.view(pages, 1, 4, 64),
            ks[:8],
            ke[:8],
            128**-0.5,
        )
        for r in range(8):
            hi = int(ke[r])
            rel = (got[r, :hi] - ref[r, :hi]).abs().max().item() / (
                ref[r, :hi].abs().max().item() + 1e-12
            )
            self.assertLess(rel, 1e-5)

    def test_4_kda_prefill_multiseq_mixed_init(self):
        from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
        from sglang.kernels.ops.attention.linear import kda_gfx950_prefill
        from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn

        g = torch.Generator(device=DEVICE).manual_seed(44)
        lens_cpu = [192, 128]
        T = sum(lens_cpu)
        mixed = (
            torch.randn(T, 4608, dtype=torch.bfloat16, device=DEVICE, generator=g) * 0.3
        )
        raw_g = (
            torch.randn(1, T, 12, 128, dtype=torch.bfloat16, device=DEVICE, generator=g)
            * 0.3
        )
        beta = (
            torch.randn(1, T, 12, dtype=torch.bfloat16, device=DEVICE, generator=g)
            * 0.3
        )
        gate = (
            torch.randn(T, 1536, dtype=torch.bfloat16, device=DEVICE, generator=g) * 0.3
        )
        A_log = torch.randn(12, dtype=torch.float32, device=DEVICE, generator=g) * 0.3
        dt_bias = (
            torch.randn(1536, dtype=torch.float32, device=DEVICE, generator=g) * 0.2
        )
        conv_w = (
            torch.randn(4608, 4, dtype=torch.float32, device=DEVICE, generator=g) * 0.2
        )
        o_norm = FusedRMSNormGated(128, eps=1e-5, activation="sigmoid").to(
            DEVICE, torch.bfloat16
        )
        with torch.no_grad():
            o_norm.weight.copy_(
                torch.randn(128, dtype=torch.bfloat16, device=DEVICE, generator=g) * 0.2
                + 1.0
            )

        # Initial states: seq 0 fresh (zeroed SSM as SGLang's pool allocator guarantees),
        # seq 1 continuing from cached prefix!
        conv_init = (
            torch.randn(4, 3, 4608, dtype=torch.bfloat16, device=DEVICE, generator=g)
            * 0.2
        )
        ssm_init = (
            torch.randn(
                4, 12, 128, 128, dtype=torch.float32, device=DEVICE, generator=g
            )
            * 0.1
        )
        ssm_init[1].zero_()
        cache_idx = torch.tensor([1, 3], dtype=torch.int32, device=DEVICE)
        has_init = torch.tensor([False, True], dtype=torch.bool, device=DEVICE)
        qsl = torch.tensor([0, 192, 320], dtype=torch.int32, device=DEVICE)

        # Reference SGLang path
        conv_ref = conv_init.clone().transpose(-1, -2)
        ssm_ref = ssm_init.clone()
        co = causal_conv1d_fn(
            mixed.transpose(0, 1),
            conv_w,
            None,
            activation="silu",
            conv_states=conv_ref,
            has_initial_state=has_init,
            cache_indices=cache_idx,
            query_start_loc=qsl,
            seq_lens_cpu=lens_cpu,
        ).transpose(0, 1)
        qq, kk, vv = co.split([1536, 1536, 1536], dim=-1)
        ref_core = kda_gfx950_prefill.extend(
            qq.view(1, T, 12, 128),
            kk.view(1, T, 12, 128),
            vv.view(1, T, 12, 128),
            raw_g,
            beta,
            ssm_states=ssm_ref,
            cache_indices=cache_idx,
            query_start_loc=qsl,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=-5.0,
            beta_is_raw=True,
            extend_seq_lens_cpu=lens_cpu,
        )
        ref_out = o_norm(ref_core.view(T, 12, 128), gate.view(T, 12, 128)).unsqueeze(0)

        # Our k31_flydsl_kda_prefill bridge
        conv_ak = conv_init.clone().transpose(-1, -2)
        ssm_ak = ssm_init.clone()
        layer = SimpleNamespace(
            bias=None,
            lower_bound=-5.0,
            conv_weights=conv_w,
            A_log=A_log,
            dt_bias=dt_bias,
        )
        fm = SimpleNamespace()
        got_out = k31_flydsl_kda_prefill(
            layer=layer,
            forward_metadata=fm,
            mixed_qkv=mixed,
            raw_g=raw_g,
            beta=beta,
            norm_gate=gate,
            norm_weight=o_norm.weight,
            norm_eps=1e-5,
            conv_states=conv_ak,
            ssm_states=ssm_ak,
            cache_indices=cache_idx,
            has_initial_state=has_init,
            query_start_loc=qsl,
            seq_lens_cpu=lens_cpu,
        )
        self.assertIsNotNone(got_out)
        # Global cosine & relative L2 vs SGLang (strictly tighter than SGLang vs FP32 ref)
        cos_o = F.cosine_similarity(
            got_out.reshape(-1).float(), ref_out.reshape(-1).float(), dim=0
        ).item()
        rel_l2 = (got_out.float() - ref_out.float()).norm().item() / (
            ref_out.float().norm().item() + 1e-12
        )
        cos_s = F.cosine_similarity(
            ssm_ak[cache_idx.long()].flatten(),
            ssm_ref[cache_idx.long()].flatten(),
            dim=0,
        ).item()
        self.assertGreater(cos_o, 0.9999)
        self.assertLess(rel_l2, 0.008)
        self.assertGreater(cos_s, 0.9999)
        self.assertTrue(
            torch.equal(conv_ak[cache_idx.long()], conv_ref[cache_idx.long()])
        )


if __name__ == "__main__":
    unittest.main()
