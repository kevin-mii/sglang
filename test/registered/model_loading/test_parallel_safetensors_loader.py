import multiprocessing as mp
import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.runners import SRTRunner, check_close_model_outputs
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="weekly", runner_config="2-gpu-large")
# backend-specific: the slabs are all-gathered over xGMI with RCCL on MI35x
register_amd_ci(est_time=120, stage="extra-a", runner_config="2-gpu-large-amd")

MODEL = "Qwen/Qwen2-0.5B"


class TestParallelSafetensorsLoader(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        mp.set_start_method("spawn", force=True)

    def test_generation_matches_safetensors(self):
        """Rank slabs gathered in the wrong place would change the generated text."""
        prompts = ["The capital of France is"]
        runner_args = dict(
            torch_dtype=torch.float16,
            model_type="generation",
            tp_size=2,
            disable_cuda_graph=True,
            disable_radix_cache=True,
            max_total_tokens=256,
        )
        with SRTRunner(MODEL, load_format="safetensors", **runner_args) as runner:
            expected = runner.forward(prompts, max_new_tokens=16)
        with SRTRunner(
            MODEL,
            load_format="parallel_safetensors",
            model_loader_extra_config={"direct_io": "always"},
            **runner_args,
        ) as runner:
            actual = runner.forward(prompts, max_new_tokens=16)

        self.assertEqual(expected.output_strs, actual.output_strs)
        check_close_model_outputs(
            hf_outputs=expected,
            srt_outputs=actual,
            prefill_tolerance=1e-6,
            decode_tolerance=1e-6,
            rouge_l_tolerance=1.0,
            debug_text="safetensors vs parallel_safetensors weight loading",
        )


if __name__ == "__main__":
    unittest.main()
