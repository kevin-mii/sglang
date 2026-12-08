"""parallel_safetensors must yield exactly the bytes safetensors stores, however it stages them."""

import errno
import os
import tempfile
import threading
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


class ThreadRanks:
    """Stands in for a process group: each rank is a thread, and a collective
    completes only once every rank has entered it (a missing rank times it out)."""

    def __init__(self, world_size: int):
        self.world_size = world_size
        self.local = threading.local()
        self.barrier = threading.Barrier(world_size, timeout=20)
        self.inputs = [None] * world_size

    def exchange(self, value):
        self.inputs[self.local.rank] = value
        self.barrier.wait()
        inputs = list(self.inputs)
        self.barrier.wait()
        return inputs

    def all_reduce(self, tensor, op, group):
        tensor.copy_(torch.stack(self.exchange(tensor.clone())).amin(dim=0))

    def all_gather_into_tensor(self, gathered, rank_slab, group):
        slabs = self.exchange(rank_slab)
        for rank, slab in enumerate(slabs):
            if rank != self.local.rank:
                gathered[rank * slab.numel() : (rank + 1) * slab.numel()] = slab
        self.barrier.wait()

    def run(self, target) -> list:
        """Run target() on every rank; return what each returned or raised."""
        results = [None] * self.world_size

        def rank_main(rank: int) -> None:
            self.local.rank = rank
            try:
                results[rank] = target()
            except BaseException as error:
                results[rank] = error

        threads = [
            threading.Thread(target=rank_main, args=(rank,))
            for rank in range(self.world_size)
        ]
        dist = parallel_safetensors.dist
        with (
            mock.patch.object(dist, "get_world_size", lambda group: self.world_size),
            mock.patch.object(dist, "get_rank", lambda group: self.local.rank),
            mock.patch.object(dist, "all_reduce", self.all_reduce),
            mock.patch.object(
                dist, "all_gather_into_tensor", self.all_gather_into_tensor
            ),
        ):
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        return results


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

    def test_read_error_on_one_rank_fails_every_rank(self):
        """A rank that raised alone would leave its peers hung in the all-gather."""
        real_preadv = os.preadv

        def failing_slab_read(fd, buffers, offset):
            if offset > 0:  # rank 1's slab; rank 0 reads from byte 0
                raise OSError(errno.EIO, "simulated read error")
            return real_preadv(fd, buffers, offset)

        def failing_open(path, use_direct_io):
            raise OSError(errno.EIO, "simulated open error")

        real_open = parallel_safetensors.open_for_read
        for failure in ("read", "open"):
            with self.subTest(failure=failure):
                ranks = ThreadRanks(world_size=2)

                def open_for_rank(path, use_direct_io):
                    opener = (
                        failing_open
                        if failure == "open" and ranks.local.rank == 1
                        else real_open
                    )
                    return opener(path, use_direct_io)

                with (
                    mock.patch.object(
                        parallel_safetensors, "agree_on_buffer_count", return_value=2
                    ),
                    mock.patch.object(
                        parallel_safetensors, "open_for_read", open_for_rank
                    ),
                    mock.patch.object(
                        parallel_safetensors.os,
                        "preadv",
                        failing_slab_read if failure == "read" else real_preadv,
                    ),
                ):
                    rank0_error, rank1_error = ranks.run(
                        lambda: dict(
                            parallel_safetensors._staged_weights(
                                self.files, ranks, num_threads=2, direct_io="never"
                            )
                        )
                    )
                self.assertIsInstance(rank1_error, OSError)
                self.assertIn(f"simulated {failure} error", str(rank1_error))
                self.assertIsInstance(rank0_error, RuntimeError)
                self.assertIn("rank 1 failed to read", str(rank0_error))


if __name__ == "__main__":
    unittest.main()
