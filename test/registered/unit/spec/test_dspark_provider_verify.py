"""A DSpark runtime's own verify layout (DSparkVerification): what the accept hands it and
what the worker does with the logits it leaves behind."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.kernel_plugins.nvidia.dspark_runtime_binding import DSparkBinding
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.dspark_components import dspark_verify, dspark_worker_v2
from sglang.srt.speculative.dspark_components.dspark_verify import TargetVerifyExecutor
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

BS, GAMMA = 2, 3


class TestProviderAccept(CustomTestCase):
    def _accept(self, *, bonus_seed):
        calls, group = [], MagicMock()

        def verify_rows(*args):
            calls.append(args)
            return tuple(torch.zeros(BS, dtype=torch.int64) for _ in range(3))

        executor = TargetVerifyExecutor.__new__(TargetVerifyExecutor)
        executor.gamma, executor.verify_num_draft_tokens = GAMMA, GAMMA + 1
        executor._block_verification, executor._tp_sync = True, object()
        executor._simulated_bonus_seed = bonus_seed
        executor._simulated_num_correct_drafts = (
            None if bonus_seed is None else torch.tensor([1])
        )
        torch.manual_seed(0)
        with (
            patch.object(dspark_verify, "accept_draft_tokens") as stock,
            patch.object(dspark_verify, "build_block_accept") as build,
        ):
            executor.accept_and_finalize(
                folded_accept=False,
                bs=BS,
                verify_ids_2d=torch.zeros(BS, GAMMA + 1, dtype=torch.int64),
                target_logits=None,
                draft_block=SimpleNamespace(vocab_shard=SimpleNamespace(gather=group)),
                sampling_info=SimpleNamespace(facts=SimpleNamespace(all_greedy=False)),
                draft_input=None,
                layout=None,
                prefix_lens=None,
                draft_tokens=None,
                target_sharded=True,
                verify_rows=verify_rows,
            )
        stock.assert_not_called()
        group.group.broadcast.assert_called_once()
        self.assertEqual(group.group.broadcast.call_args.kwargs, {"src": 0})
        self.assertIs(
            build.call_args.kwargs["sync_site"], SpecTpSyncSite.DSPARK_ACCEPT_GRAPH
        )
        self.assertIsNone(build.call_args.kwargs["simulated_num_correct_drafts"])
        return calls

    def test_simulation_does_not_change_what_the_provider_is_called_with(self):
        ((accept, final),) = self._accept(bonus_seed=None)
        self.assertEqual((accept.shape, final.shape), ((BS, GAMMA), (BS,)))
        ((sim_accept, sim_final),) = self._accept(bonus_seed=7)
        self.assertTrue(torch.equal(accept, sim_accept))
        self.assertTrue(torch.equal(final, sim_final))

    def test_a_runtime_reads_the_seed_through_its_binding(self):
        worker = object.__new__(DSparkWorkerV2)
        binding = DSparkBinding(worker, frozenset({"simulated_bonus_seed"}))
        for seed in (None, 7, 8):
            worker._verify_executor = SimpleNamespace(_simulated_bonus_seed=seed)
            self.assertEqual(binding.pull("simulated_bonus_seed"), seed)


class TestWorkerAroundAProviderAccept(CustomTestCase):
    def _step(self, *, accepts=True, observers_read=False):
        """One decode step whose provider accepts when it may; returns the worker, the
        output and the ``eligible`` it saw."""
        output = MagicMock(vocab_slice=None)
        output.replace_next_token_logits.side_effect = lambda logits: setattr(
            output, "next_token_logits", logits
        )
        output.next_token_logits = "provider rows"
        seen = []

        def prepare(out, *, eligible, **kwargs):
            seen.append(eligible)
            if eligible and accepts:
                return "verify_rows"
            out.replace_next_token_logits("batch order")

        worker = MagicMock()
        worker._verification = SimpleNamespace(prepare=prepare)
        worker._observers_read_logits = observers_read
        worker._simulated_num_correct_drafts = worker._verify_epilogue = None
        worker._target_is_ergo = worker._prepare_inputs_once = False
        worker._draft_context = nullcontext
        worker._observers.segment = lambda _: nullcontext()
        worker._verify_planner.should_run_compact.return_value = False
        worker._verify_planner.schedule_layout.return_value = None
        worker._verify_planner.mode_value = "static"
        worker._simulate_acc_len = 0
        executor = worker._verify_executor
        executor.verify_epilogue = None
        executor.target_logits_on_shard.return_value = False
        executor.run_non_compact.return_value.logits_output = output
        block = SimpleNamespace(draft_tokens=None, greedy_mask=None)
        worker._resolve_vp_verify_logits.return_value = (False, block)
        proposal = worker._proposer.propose.return_value
        proposal.draft_block, proposal.acceptance_features = block, None
        verify = worker.target_worker.model_runner.sampling_pipeline.bind_verify
        verify.return_value.needs_host_tree = False
        verify.return_value.adjust.side_effect = lambda out, **_: (
            out.next_token_logits,
            None,
        )
        batch = MagicMock(hisparse_coordinator=None)
        batch.forward_mode.is_idle.return_value = False
        batch.seq_lens = MagicMock(__len__=lambda _: BS)
        batch.sampling_info.facts = SimpleNamespace(
            all_greedy=False, edits_logits=False
        )
        with (
            get_parallel().override(attn_dp_enabled=False),
            patch.object(dspark_worker_v2, "DFlashDraftInputV2", MagicMock),
            patch.object(dspark_worker_v2, "alloc_verify_window"),
            patch.object(dspark_worker_v2, "VerifyRows"),
            patch.object(dspark_worker_v2, "make_next_draft_input"),
            patch.object(dspark_worker_v2, "GenerationBatchResult"),
            patch.object(dspark_worker_v2, "SpeculativeSamplingMaskCapture") as mask,
            patch.object(torch, "get_device_module"),
        ):
            mask.from_logits.return_value = None
            worker._future_relay_in_graph.return_value = None
            DSparkWorkerV2._forward_decode(worker, batch, None)
        (eligible,) = seen
        return worker, output, eligible

    def test_rows_in_the_providers_order_do_not_outlive_the_accept(self):
        worker, output, eligible = self._step()
        self.assertTrue(eligible)
        accept = worker._verify_executor.accept_and_finalize.call_args.kwargs
        self.assertEqual(accept["verify_rows"], "verify_rows")
        self.assertIsNone(output.next_token_logits)

    def test_a_declined_step_accepts_on_the_restored_logits(self):
        worker, output, _ = self._step(accepts=False)
        accept = worker._verify_executor.accept_and_finalize.call_args.kwargs
        self.assertIsNone(accept["verify_rows"])
        self.assertEqual(accept["target_logits"], "batch order")
        self.assertEqual(output.next_token_logits, "batch order")

    def test_an_observer_that_reads_the_logits_makes_the_provider_decline(self):
        worker, _, eligible = self._step(observers_read=True)
        self.assertFalse(eligible)
        observed = worker._observers.observe_verify_step.call_args.kwargs
        self.assertEqual(observed["target_logits"], "batch order")


if __name__ == "__main__":
    unittest.main()
