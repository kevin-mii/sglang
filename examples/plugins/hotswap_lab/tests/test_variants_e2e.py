"""GPU end to end: resident variants on a small model with deterministic inference.

    SGLANG_HOTSWAP_LAB_TEST_MODEL=Qwen/Qwen3-0.6B python -m pytest tests/test_variants_e2e.py -s
"""

import os
import textwrap
import unittest

os.environ["SGLANG_HOTSWAP_LAB"] = "1"

MODEL = os.environ.get("SGLANG_HOTSWAP_LAB_TEST_MODEL", "Qwen/Qwen3-0.6B")
PROMPTS = ["The capital of France is", "def fibonacci(n):", "A haiku about the ocean:"]
SP = {"temperature": 0, "max_new_tokens": 16}

NOOP = "# identical computation, separate graphs\n"
PERTURB = textwrap.dedent(
    """
    import functools

    def make_forward(original):
        @functools.wraps(original)
        def forward(*args, **kwargs):
            out = original(*args, **kwargs)
            out.next_token_logits[:, 0] += 1e4  # token 0 always wins
            return out
        return forward
    """
)


def _gpu():
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


@unittest.skipUnless(_gpu(), "needs a GPU")
class TestVariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tempfile

        import sglang as sgl

        cls.dir = tempfile.TemporaryDirectory()
        cls.paths = {}
        for name, src in (("noop", NOOP), ("perturb", PERTURB)):
            p = os.path.join(cls.dir.name, f"{name}.py")
            with open(p, "w") as f:
                f.write(src)
            cls.paths[name] = p
        cls.engine = sgl.Engine(
            model_path=MODEL,
            disable_prefill_cuda_graph=True,
            enable_deterministic_inference=True,
            cuda_graph_max_bs_decode=8,
        )

    @classmethod
    def tearDownClass(cls):
        cls.engine.shutdown()
        cls.dir.cleanup()

    def gen(self):
        return [o["output_ids"] for o in self.engine.generate(PROMPTS, SP)]

    def test_variants_isolated_and_base_restored(self):
        from sglang_hotswap_lab import activate, load_variant, status, unload_variant

        base = self.gen()
        load_variant(self.engine, "noop", self.paths["noop"], capture_bs=[1, 4])
        load_variant(self.engine, "perturb", self.paths["perturb"], capture_bs=[1, 4])
        for _ in range(3):
            activate(self.engine, "noop")
            self.assertEqual(self.gen(), base)
            activate(self.engine, "perturb")
            self.assertTrue(all(set(ids) == {0} for ids in self.gen()))
            activate(self.engine, "base")
            self.assertEqual(self.gen(), base)
        activate(self.engine, "perturb")
        unload_variant(self.engine, "perturb")  # unloading the active one falls back to base
        self.assertEqual(status(self.engine)["active"], "base")
        unload_variant(self.engine, "noop")
        self.assertEqual(self.gen(), base)


if __name__ == "__main__":
    unittest.main()
