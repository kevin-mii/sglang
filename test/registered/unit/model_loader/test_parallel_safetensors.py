"""parallel_safetensors must yield exactly the bytes safetensors stores, however it stages them."""

import tempfile
import unittest
from unittest import mock

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from sglang.srt.model_loader import parallel_safetensors
from sglang.srt.model_loader.parallel_safetensors import (
    DIRECT_IO_ALIGN,
    READ_CHUNK_BYTES,
    parallel_safetensors_weights_iterator,
    plan_rank_reads,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")
# backend-specific: the O_DIRECT + pinned H2D path targets ROCm's MI35x startup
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

    def test_retained_tensors_match_safetensors(self):
        """A loader that keeps every yielded tensor must not see a staging buffer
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
                            parallel_safetensors_weights_iterator(
                                self.files, load_group=None, direct_io=direct_io
                            )
                        )
                    self.assertEqual(retained.keys(), self.expected.keys())
                    for name, tensor in retained.items():
                        self.assertTrue(
                            torch.equal(tensor.cpu(), self.expected[name]), name
                        )


if __name__ == "__main__":
    unittest.main()
