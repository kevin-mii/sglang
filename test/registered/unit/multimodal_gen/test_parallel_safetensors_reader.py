"""parallel_safetensors must yield exactly the bytes safetensors stores, however it stages them."""

import tempfile
import unittest
from unittest import mock

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from sglang.multimodal_gen.runtime.loader import weight_readers
from sglang.multimodal_gen.runtime.loader.weight_load_plan import WeightLoadPlan
from sglang.multimodal_gen.runtime.loader.weight_readers import (
    FALLBACK_READER,
    ParallelSafetensorsReader,
    parallel_safetensors,
    select_weight_reader,
)
from sglang.multimodal_gen.runtime.loader.weight_readers.parallel_safetensors import (
    DIRECT_IO_ALIGN,
    READ_CHUNK_BYTES,
    plan_rank_reads,
    stage_safetensors_on_gpu,
)
from sglang.multimodal_gen.runtime.loader.weight_utils import (
    safetensors_weights_iterator,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(
    est_time=15, stage="base-b-diffusion-unit", runner_config="1-gpu-large"
)
# backend-specific: the O_DIRECT + pinned H2D path targets ROCm's MI35x cold starts
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")


class TestPlanRankReads(CustomTestCase):
    def test_rank_slabs_tile_the_file_on_aligned_boundaries(self):
        """A gap or overlap between rank slabs silently corrupts the gathered file."""
        for file_size in (1, DIRECT_IO_ALIGN - 1, 3 * READ_CHUNK_BYTES + 12345):
            for world_size in (1, 2, 3, 8):
                for num_threads in (1, 16):
                    covered = []
                    for rank in range(world_size):
                        slab_bytes, reads = plan_rank_reads(
                            file_size, world_size, rank, num_threads
                        )
                        self.assertEqual(slab_bytes % DIRECT_IO_ALIGN, 0)
                        self.assertGreaterEqual(slab_bytes * world_size, file_size)
                        for offset, length in reads:
                            self.assertEqual(offset % DIRECT_IO_ALIGN, 0)
                            self.assertGreaterEqual(offset, rank * slab_bytes)
                            self.assertLessEqual(
                                offset + length, (rank + 1) * slab_bytes
                            )
                        covered += reads
                    covered.sort()
                    end = 0
                    for offset, length in covered:
                        self.assertEqual(offset, end)
                        end = offset + length
                    self.assertEqual(end, file_size)


class TestSelection(CustomTestCase):
    def test_the_environment_switch_picks_it_unless_keys_are_filtered(self):
        with (
            mock.patch.object(
                ParallelSafetensorsReader,
                "is_available",
                classmethod(lambda cls: True),
            ),
            mock.patch.object(
                weight_readers.envs, "SGLANG_DIFFUSION_PARALLEL_SAFETENSORS", True
            ),
        ):
            self.assertEqual(select_weight_reader().name, "parallel_safetensors")
            # it stages whole files, so a caller that filters keys keeps the mapping
            self.assertEqual(
                select_weight_reader(needs_key_filter=True).name,
                FALLBACK_READER.name,
            )


@unittest.skipUnless(torch.cuda.is_available(), "requires a GPU")
class TestParallelSafetensorsParity(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        generator = torch.Generator().manual_seed(0)
        cls.files = []
        for file_index in range(4):
            # an odd-length F16 tensor leaves the F32 after it 2-byte aligned
            tensors = {
                f"f{file_index}.a": torch.randn(7, generator=generator).half(),
                f"f{file_index}.b": torch.randn(1031, 517, generator=generator).float(),
                f"f{file_index}.c": torch.randint(
                    0, 255, (300_001,), generator=generator, dtype=torch.uint8
                ),
            }
            path = f"{cls.tmp.name}/model-{file_index}.safetensors"
            save_file(tensors, path)
            cls.files.append(path)
        cls.expected = {}
        for path in cls.files:
            with safe_open(path, framework="pt") as reader:
                for name in reader.keys():
                    cls.expected[name] = reader.get_tensor(name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def assert_matches_safetensors(self, loaded: dict[str, torch.Tensor]) -> None:
        self.assertEqual(loaded.keys(), self.expected.keys())
        for name, tensor in loaded.items():
            self.assertTrue(torch.equal(tensor.cpu(), self.expected[name]), name)

    def test_retained_tensors_match_safetensors(self):
        """A caller that keeps every yielded tensor must not see a staging buffer
        refilled under it, with one or two buffers and either read path."""
        for buffer_count in (0, 1, 2):
            for direct_io in ("always", "never"):
                with self.subTest(buffer_count=buffer_count, direct_io=direct_io):
                    with mock.patch.object(
                        parallel_safetensors,
                        "agree_on_buffer_count",
                        return_value=buffer_count,
                    ):
                        retained = dict(
                            stage_safetensors_on_gpu(
                                self.files, None, direct_io=direct_io
                            )
                        )
                    self.assert_matches_safetensors(retained)

    def test_yielded_tensors_own_aligned_storage(self):
        """A view into the staging buffer pins the whole buffer for the life of the
        model, and its safetensors offset breaks kernels that need 16-byte alignment."""
        for name, tensor in stage_safetensors_on_gpu(self.files, None):
            self.assertEqual(tensor.untyped_storage().nbytes(), tensor.nbytes, name)
            self.assertEqual(tensor.data_ptr() % 16, 0, name)

    def test_device_bound_load_reaches_the_reader(self):
        """The environment switch must take effect through the loader's iterator."""
        plan = WeightLoadPlan(checkpoint_load_device=torch.device("cuda"))
        with mock.patch.object(
            weight_readers.envs, "SGLANG_DIFFUSION_PARALLEL_SAFETENSORS", True
        ):
            loaded = dict(
                safetensors_weights_iterator(self.files, weight_load_plan=plan)
            )
        self.assertTrue(all(tensor.is_cuda for tensor in loaded.values()))
        self.assert_matches_safetensors(loaded)


if __name__ == "__main__":
    unittest.main()
