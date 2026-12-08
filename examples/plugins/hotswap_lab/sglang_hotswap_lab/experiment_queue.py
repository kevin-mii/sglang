"""A small experiment queue in front of one engine with resident variants.

Every engine call runs on one executor thread (the caller of ``run_forever``),
so experiments never overlap: timing numbers are taken on an otherwise idle
engine. Scheduling policy, in order:

1. lower ``priority`` first;
2. among equals, a job whose variant is active, then one whose variant is
   resident (no capture needed), then the oldest;
3. a timing job longer than ``slice_rounds`` A/B rounds runs one slice at a time
   and re-enters the queue, so a higher-priority job can run between slices.

Resident variants are capped at ``max_resident``; the least recently used one
without pending jobs is unloaded to make room.

Job kinds:

- ``outputs``: greedy tokens and logprobs of ``prompts`` under the variant,
  compared with the base variant's on the same prompts.
- ``ab_timing``: decode ms/step at batch size ``bs`` alternating base and the
  variant for ``rounds`` rounds; reports per-round ratios.
- ``admin``: an arbitrary callable (load/activate/unload from the HTTP layer).
"""

from __future__ import annotations

import hashlib
import itertools
import queue
import statistics
import threading
import time
from pathlib import Path

from . import activate, load_variant, unload_variant
from .variants import BASE

_DEFAULT_PROMPTS = [
    "The capital of France is",
    "Write the numbers from one to ten in words:",
    "def fibonacci(n):",
    "A haiku about the ocean:",
]


class Job:
    def __init__(self, *, seq, spec):
        self.seq = seq
        self.id = spec.get("id") or f"job-{seq}"
        self.spec = spec
        self.priority = int(spec.get("priority", 10))
        self.variant = spec.get("variant", BASE)
        self.state = "queued"
        self.result = {}
        self.error = None
        self.submitted = time.time()
        self.started = None
        self.finished = None
        self.slices = 0
        self.done = threading.Event()

    def view(self):
        return {
            "id": self.id,
            "agent": self.spec.get("agent"),
            "kind": self.spec.get("kind"),
            "variant": self.variant,
            "priority": self.priority,
            "state": self.state,
            "slices": self.slices,
            "queue_wait_s": None if self.started is None else round(self.started - self.submitted, 3),
            "run_s": None if self.finished is None or self.started is None else round(self.finished - self.started, 3),
            "result": self.result,
            "error": self.error,
        }


class ExperimentQueue:
    def __init__(self, engine, *, max_resident=8, slice_rounds=2):
        self.engine = engine
        self.max_resident = max_resident
        self.slice_rounds = slice_rounds
        self.jobs = {}
        self._pending = []
        self._cv = threading.Condition()
        self._seq = itertools.count()
        self.active = BASE
        self.resident = {}  # name -> (sha256, last_used)
        self._base_ref = {}
        self.stats = {"loads": 0, "load_s": 0.0, "switches": 0, "evictions": 0, "replacements": 0}

    # ---- submission ------------------------------------------------------

    def submit(self, spec, admin_fn=None):
        with self._cv:
            job = Job(seq=next(self._seq), spec=dict(spec))
            job.admin_fn = admin_fn
            if admin_fn is not None:
                job.priority = -1
            self.jobs[job.id] = job
            self._pending.append(job)
            self._cv.notify()
        return job

    def run_admin(self, fn, timeout=600):
        job = self.submit({"kind": "admin"}, admin_fn=fn)
        job.done.wait(timeout)
        if job.error:
            raise RuntimeError(job.error)
        return job.result

    # ---- executor --------------------------------------------------------

    def _pick(self):
        def key(job):
            locality = 0 if job.variant == self.active else 1 if job.variant in self.resident or job.variant == BASE else 2
            return (job.priority, locality, job.seq)

        job = min(self._pending, key=key)
        self._pending.remove(job)
        return job

    def run_forever(self, stop_event=None):
        while stop_event is None or not stop_event.is_set():
            with self._cv:
                while not self._pending:
                    if not self._cv.wait(timeout=0.5) and stop_event is not None and stop_event.is_set():
                        return
                job = self._pick()
            self._run(job)

    def drain(self):
        """Run until the queue is empty (for scripted, single-threaded use)."""
        while True:
            with self._cv:
                if not self._pending:
                    return
                job = self._pick()
            self._run(job)

    def _run(self, job):
        job.state = "running"
        job.started = job.started or time.time()
        try:
            kind = job.spec.get("kind")
            if kind == "admin":
                job.result = job.admin_fn()
                finished = True
            else:
                self._ensure_resident(job)
                if kind == "outputs":
                    job.result = self._outputs(job)
                    finished = True
                elif kind == "ab_timing":
                    finished = self._ab_slice(job)
                else:
                    raise ValueError(f"unknown job kind {kind!r}")
        except Exception as exc:
            job.error = f"{type(exc).__name__}: {exc}"
            finished = True
        if finished:
            job.state = "failed" if job.error else "done"
            job.finished = time.time()
            job.done.set()
        else:
            job.state = "queued"
            with self._cv:
                self._pending.append(job)

    # ---- variants --------------------------------------------------------

    def _ensure_resident(self, job):
        name = job.variant
        if name == BASE:
            return
        path = job.spec["path"]
        sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if name in self.resident:
            if self.resident[name][0] == sha:
                self.resident[name] = (sha, time.time())
                return
            # The agent edited its candidate under the same name: replace it.
            self._unload(name)
            self.stats["replacements"] += 1
        while len(self.resident) >= self.max_resident:
            self._evict()
        t0 = time.perf_counter()
        load_variant(self.engine, name, path, capture_bs=job.spec.get("capture_bs"), sha256=sha)
        self.stats["loads"] += 1
        self.stats["load_s"] += time.perf_counter() - t0
        self.resident[name] = (sha, time.time())

    def _evict(self):
        waiting = {j.variant for j in self._pending}
        idle = [n for n in self.resident if n not in waiting and n != self.active]
        victim = min(idle or self.resident, key=lambda n: self.resident[n][1])
        self._unload(victim)
        self.stats["evictions"] += 1

    def _unload(self, name):
        if self.active == name:
            self._switch(BASE)
        unload_variant(self.engine, name)
        self.resident.pop(name, None)

    def _switch(self, name):
        if name != self.active:
            activate(self.engine, name)
            self.active = name
            self.stats["switches"] += 1

    # ---- job kinds -------------------------------------------------------

    def _greedy(self, prompts, max_new_tokens):
        outs = self.engine.generate(
            prompts,
            {"temperature": 0, "max_new_tokens": max_new_tokens},
            return_logprob=True,
        )
        return [
            (o["output_ids"], [t[0] for t in o["meta_info"]["output_token_logprobs"]])
            for o in outs
        ]

    def _outputs(self, job):
        prompts = job.spec.get("prompts") or _DEFAULT_PROMPTS
        n = int(job.spec.get("max_new_tokens", 32))
        key = (tuple(prompts), n)
        if key not in self._base_ref:
            self._switch(BASE)
            self._base_ref[key] = self._greedy(prompts, n)
        self._switch(job.variant)
        outs = self._greedy(prompts, n)
        ref = self._base_ref[key]
        drift = [
            max((abs(a - b) for a, b in zip(lp, rlp)), default=0.0)
            for (_, lp), (_, rlp) in zip(outs, ref)
        ]
        return {
            "n_prompts": len(prompts),
            "n_tokens_differ_from_base": sum(o[0] != r[0] for o, r in zip(outs, ref)),
            "max_logprob_drift": max(drift),
            "output_ids": [o[0] for o in outs] if job.spec.get("return_ids") else None,
        }

    def _decode_ms(self, bs, steps):
        prompts = [f"Count slowly: {i}," for i in range(bs)]
        short = {"temperature": 0, "max_new_tokens": 1, "ignore_eos": True}
        long = {"temperature": 0, "max_new_tokens": steps, "ignore_eos": True}
        self.engine.generate(prompts, long)
        t0 = time.perf_counter()
        self.engine.generate(prompts, short)
        t1 = time.perf_counter()
        self.engine.generate(prompts, long)
        t2 = time.perf_counter()
        return ((t2 - t1) - (t1 - t0)) / (steps - 1) * 1e3

    def _ab_slice(self, job):
        bs = int(job.spec.get("bs", 8))
        steps = int(job.spec.get("steps", 128))
        total = int(job.spec.get("rounds", 4))
        r = job.result
        r.setdefault("base_ms", [])
        r.setdefault("variant_ms", [])
        for _ in range(min(self.slice_rounds, total - len(r["base_ms"]))):
            for name, out in ((BASE, r["base_ms"]), (job.variant, r["variant_ms"])):
                self._switch(name)
                out.append(round(self._decode_ms(bs, steps), 4))
        job.slices += 1
        ratios = [v / b for b, v in zip(r["base_ms"], r["variant_ms"])]
        r["ratio_median"] = round(statistics.median(ratios), 4)
        r["ratio_min"] = round(min(ratios), 4)
        r["ratio_max"] = round(max(ratios), 4)
        return len(r["base_ms"]) >= total

    def snapshot(self):
        return {
            "active": self.active,
            "resident": list(self.resident),
            "pending": [j.id for j in self._pending],
            "stats": {k: round(v, 3) if isinstance(v, float) else v for k, v in self.stats.items()},
        }
