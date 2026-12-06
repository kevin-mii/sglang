"""verify_metadata against the op sequence of
TritonAttnBackend._update_target_verify_buffers that it replaces."""

import unittest

import torch

from sglang.kernels.ops.attention.verify_metadata_fused import verify_metadata
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

# backend-specific: the one-launch metadata is a launch cut of the gfx950 DFLASH verify step.
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")

_POISON = -7


def _buffers(bs: int):
    """The backend's graph buffers (and dtypes), two cells longer than it writes."""

    def full(n, dtype):
        return torch.full((n,), _POISON, dtype=dtype, device="cuda")

    return dict(
        qo_indptr=full(bs + 3, torch.int64),
        kv_indptr=full(bs + 3, torch.int32),
        mask_indptr=full(bs + 3, torch.int64),
        win_indptr=full(bs + 3, torch.int32),
        win_offsets=full(bs + 2, torch.int32),
    )


def _unfused(seq_lens, n, window, qo_indptr, kv_indptr, mask_indptr, **win):
    bs = seq_lens.numel()
    qo_indptr[: bs + 1] = torch.arange(
        0, (1 + bs) * n, step=n, dtype=torch.int32, device="cuda"
    )
    kv_indptr[1 : bs + 1] = torch.cumsum(seq_lens, dim=0)
    mask_indptr[1 : bs + 1] = torch.cumsum(n * (seq_lens + n), dim=0)
    if window is None:
        return None, None
    lens = torch.minimum(seq_lens, torch.tensor(window))
    win["win_indptr"][1 : bs + 1] = torch.cumsum(lens, dim=0)
    starts = seq_lens - lens
    win["win_offsets"][:bs] = starts
    return lens, starts


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA (triton kernel)")
class TestVerifyMetadataFused(CustomTestCase):
    def test_matches_unfused_buffers(self):
        """Every buffer holds the unfused values and nothing past them is
        written: cell 0 of the kv / mask / window indptrs and the cells after
        bs + 1 stay as they were. 6 and 17 rows leave masked lanes in the block,
        16 fills it; the sequence lengths straddle the window, so some rows
        start at 0."""
        gen = torch.Generator(device="cuda").manual_seed(0)
        n, window = 6, 2048
        for dtype, bs in ((torch.int32, 6), (torch.int64, 16), (torch.int32, 17)):
            with self.subTest(dtype=dtype, bs=bs):
                seq_lens = torch.randint(
                    100, 130_000, (bs,), dtype=dtype, device="cuda", generator=gen
                )
                seq_lens[::3] = torch.tensor(
                    [1, window - 1, window, window + 1, 7, 2047][: len(seq_lens[::3])],
                    dtype=dtype,
                    device="cuda",
                )
                want, got = _buffers(bs), _buffers(bs)
                want_lens, want_starts = _unfused(seq_lens, n, window, **want)
                got_lens, got_starts = verify_metadata(
                    seq_lens,
                    n,
                    got["qo_indptr"][: bs + 1],
                    got["kv_indptr"][: bs + 1],
                    got["mask_indptr"][: bs + 1],
                    window,
                    got["win_indptr"],
                    got["win_offsets"],
                )
                for name in want:
                    self.assertTrue(
                        torch.equal(got[name], want[name]),
                        f"{name}: {got[name].tolist()} != {want[name].tolist()}",
                    )
                self.assertEqual(got_lens.dtype, want_lens.dtype)
                self.assertTrue(torch.equal(got_lens, want_lens))
                self.assertTrue(torch.equal(got_starts, want_starts))

    def test_no_window_leaves_window_buffers_alone(self):
        """A backend with no window rail hands seq_lens in the window slots; the
        kernel must not write through them."""
        bs, n = 5, 4
        seq_lens = torch.tensor([9, 1, 300, 4096, 17], dtype=torch.int32, device="cuda")
        kept = seq_lens.clone()
        want, got = _buffers(bs), _buffers(bs)
        _unfused(seq_lens, n, None, **want)
        lens, starts = verify_metadata(
            seq_lens,
            n,
            got["qo_indptr"][: bs + 1],
            got["kv_indptr"][: bs + 1],
            got["mask_indptr"][: bs + 1],
        )
        self.assertIsNone(lens)
        self.assertIsNone(starts)
        self.assertTrue(torch.equal(seq_lens, kept))
        for name in ("qo_indptr", "kv_indptr", "mask_indptr"):
            self.assertTrue(torch.equal(got[name], want[name]), name)


if __name__ == "__main__":
    unittest.main()
