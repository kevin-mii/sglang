"""CPU tests for the experiment queue's scheduling policy, with a fake engine."""

import itertools
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sglang_hotswap_lab as lab  # noqa: E402
from sglang_hotswap_lab import experiment_queue as eq  # noqa: E402


class FakeEngine:
    def __init__(self):
        self.calls = []
        self.active = "base"
        self.loaded = {"base"}
        self._clock = itertools.count()

    def generate(self, prompts, sampling_params, return_logprob=False):
        n = sampling_params["max_new_tokens"]
        tok = 1 if self.active.startswith("diff") else 0
        return [
            {"output_ids": [tok] * n, "meta_info": {"output_token_logprobs": [(-0.1 * tok, 0, None)] * n}}
            for _ in prompts
        ]


@pytest.fixture
def fake(monkeypatch, tmp_path):
    engine = FakeEngine()

    def load(e, name, path, capture_bs=None, sha256=None):
        e.calls.append(("load", name))
        e.loaded.add(name)
        return {"sha256": sha256}

    def act(e, name, flush=True):
        assert name in e.loaded
        e.calls.append(("activate", name))
        e.active = name

    def unload(e, name):
        e.calls.append(("unload", name))
        e.loaded.discard(name)

    monkeypatch.setattr(eq, "load_variant", load)
    monkeypatch.setattr(eq, "activate", act)
    monkeypatch.setattr(eq, "unload_variant", unload)
    monkeypatch.setattr(eq.ExperimentQueue, "_decode_ms", lambda self, bs, steps: 2.0 if self.active == "slow" else 1.0)

    def cand(name, text="x = 1\n"):
        p = tmp_path / f"{name}.py"
        p.write_text(text)
        return str(p)

    return engine, cand


def test_outputs_compare_against_base(fake):
    engine, cand = fake
    q = eq.ExperimentQueue(engine)
    same = q.submit({"kind": "outputs", "variant": "same", "path": cand("same")})
    diff = q.submit({"kind": "outputs", "variant": "diff", "path": cand("diff")})
    q.drain()
    assert same.result["n_tokens_differ_from_base"] == 0
    assert diff.result["n_tokens_differ_from_base"] == len(eq._DEFAULT_PROMPTS)
    assert diff.result["max_logprob_drift"] > 0


def test_priority_runs_between_timing_slices(fake):
    engine, cand = fake
    q = eq.ExperimentQueue(engine, slice_rounds=1)
    long = q.submit({"kind": "ab_timing", "variant": "slow", "path": cand("slow"), "rounds": 3})
    q._run(q._pick())  # first slice of the long job
    urgent = q.submit({"kind": "outputs", "variant": "base", "priority": 0})
    order = []
    while q._pending:
        job = q._pick()
        order.append(job.id)
        q._run(job)
    assert order[0] == urgent.id
    assert long.result["ratio_median"] == 2.0
    assert long.slices == 3


def test_prefers_active_variant_then_resident(fake):
    engine, cand = fake
    q = eq.ExperimentQueue(engine)
    a1 = q.submit({"kind": "outputs", "variant": "a", "path": cand("a")})
    q._run(q._pick())
    b = q.submit({"kind": "outputs", "variant": "b", "path": cand("b")})
    a2 = q.submit({"kind": "outputs", "variant": "a", "path": cand("a")})
    assert q._pick() is a2
    assert a1.state == "done" and b.state == "queued"


def test_lru_eviction_and_replacement(fake):
    engine, cand = fake
    q = eq.ExperimentQueue(engine, max_resident=2)
    for name in ("a", "b", "c"):
        q.submit({"kind": "outputs", "variant": name, "path": cand(name)})
        q.drain()
    assert set(q.resident) == {"b", "c"} and q.stats["evictions"] == 1
    q.submit({"kind": "outputs", "variant": "c", "path": cand("c", "x = 2\n")})
    q.drain()
    assert q.stats["replacements"] == 1 and ("unload", "c") in engine.calls


def test_failed_job_reports_error(fake):
    engine, cand = fake
    q = eq.ExperimentQueue(engine)
    job = q.submit({"kind": "nope", "variant": "base"})
    q.drain()
    assert job.state == "failed" and "unknown job kind" in job.error


def test_rpc_names_are_namespaced():
    assert all(name.startswith("hotswap_") for name in lab.RPCS)
