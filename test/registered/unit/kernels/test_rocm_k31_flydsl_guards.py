"""CPU-safe unit tests for Kimi-K3.1 ROCm FlyDSL guards and monokernel AST compatibility."""

from __future__ import annotations

import ast
import inspect
import textwrap
import unittest

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=10, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


class TestRocmK31FlydslGuards(unittest.TestCase):
    def test_cpu_safe_imports_and_no_moe_a4w4(self):
        from sglang.kernels.ops import rocm_k31_dcp_mla_flydsl, rocm_k31_flydsl

        self.assertFalse(hasattr(rocm_k31_flydsl, "k31_flydsl_mxfp4_moe_a4w4"))
        self.assertFalse(hasattr(rocm_k31_flydsl, "warmup_mxfp4_moe_a4w4"))
        self.assertTrue(callable(rocm_k31_flydsl.k31_flydsl_router_top16))
        self.assertTrue(callable(rocm_k31_flydsl.k31_flydsl_sparse_mla_decode))
        self.assertTrue(callable(rocm_k31_flydsl.k31_flydsl_fp4_prefill_score))
        self.assertTrue(callable(rocm_k31_flydsl.k31_flydsl_kda_prefill))
        self.assertTrue(
            callable(rocm_k31_dcp_mla_flydsl.k31_flydsl_dcp8_q_bproj_wuk_gather)
        )
        self.assertTrue(
            callable(rocm_k31_dcp_mla_flydsl.k31_flydsl_dcp8_lse_combine_vup)
        )

    def test_forward_absorb_rocm_prepare_mono_pre_ast_contract(self):
        """Preserve the exact _mono_pre AST shape required by sgl-amd-mono's _mono_pre_q_view."""
        from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm import (
            DeepseekMLARocmForwardMixin,
        )

        src = textwrap.dedent(
            inspect.getsource(DeepseekMLARocmForwardMixin.forward_absorb_rocm_prepare)
        )
        fn = ast.parse(src).body[0]

        # 1. No reflective calls like locals() anywhere in the function.
        reflective = {"locals", "vars", "globals", "setattr", "delattr", "exec", "eval"}
        for node in ast.walk(fn):
            if isinstance(node, ast.Call):
                callee = getattr(node.func, "id", getattr(node.func, "attr", None))
                self.assertNotIn(callee, reflective)

        # 2. Find the `if self.q_lora_rank is not None and pre is not None:` guard
        #    and assert the very next statement is `... = self._split_q_nope_pe(q, latent_cache)`.
        guard_idx = None
        for i, stmt in enumerate(fn.body):
            if (
                isinstance(stmt, ast.If)
                and ast.unparse(stmt.test)
                == "self.q_lora_rank is not None and pre is not None"
            ):
                guard_idx = i
                break
        self.assertIsNotNone(guard_idx)
        nxt = fn.body[guard_idx + 1]
        self.assertIsInstance(nxt, ast.Assign)
        self.assertEqual(
            ast.unparse(nxt.value), "self._split_q_nope_pe(q, latent_cache)"
        )

        # 3. Verify q_replicate_active preserves the 4-term conjunction form.
        qrep_assign = next(
            s
            for s in fn.body[:guard_idx]
            if isinstance(s, ast.Assign)
            and len(s.targets) == 1
            and isinstance(s.targets[0], ast.Name)
            and s.targets[0].id == "q_replicate_active"
        )
        self.assertIsInstance(qrep_assign.value, ast.BoolOp)
        self.assertEqual(len(qrep_assign.value.values), 4)


if __name__ == "__main__":
    unittest.main()
