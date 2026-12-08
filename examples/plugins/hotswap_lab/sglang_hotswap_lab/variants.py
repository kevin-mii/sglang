"""Resident model variants in one running engine, switched in milliseconds.

A *variant* is a trusted candidate module plus its own set of decode graphs,
captured once (for a chosen subset of batch sizes) next to the base graphs.
Switching variants only rebinds ``model.forward``, swaps the decode graph runner
and re-applies the variant's Python-level patches for eager paths; no graph is
captured or freed on a switch.

Candidate module protocol (all optional):

- ``make_forward(original) -> callable``: the served ``model.forward``
  (identity when absent).
- ``apply(model)`` / ``revert(model)``: process-wide patches (an op's kernel, a
  config table) that must be live while the variant serves. They are applied
  while the variant's graphs are captured, and on every switch to the variant;
  they are reverted on every switch away from it. Captured graphs keep the
  kernels they captured, so only eager paths depend on this.

Isolation contract:

- One active variant per engine; every switch happens on an idle scheduler and
  flushes the prefix cache, so no KV computed by one variant is read by another.
- The attention backend's graph metadata buffers and the static input buffers
  are shared by all variants (they are refilled before every replay and graphs
  replay serially); ``init_cuda_graph_state`` is therefore not re-run for a
  variant, which would orphan the buffers the base graphs captured.
"""

import contextlib
import functools
import hashlib
import importlib.util
import logging
import sys
import time
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

BASE = "base"


class Variant:
    def __init__(self, *, name, forward, runner, capture_bs, module, sha256, capture_s):
        self.name = name
        self.forward = forward
        self.runner = runner
        self.capture_bs = capture_bs
        self.module = module
        self.sha256 = sha256
        self.capture_s = capture_s

    def apply(self, model):
        fn = getattr(self.module, "apply", None) if self.module else None
        if fn is not None:
            fn(model)

    def revert(self, model):
        fn = getattr(self.module, "revert", None) if self.module else None
        if fn is not None:
            fn(model)

    def summary(self):
        return {
            "name": self.name,
            "sha256": self.sha256,
            "capture_bs": self.capture_bs,
            "capture_s": self.capture_s,
        }


class VariantTable:
    """Per-ModelRunner table of resident variants."""

    def __init__(self, model_runner):
        self.model_runner = model_runner
        model = model_runner.model
        base = Variant(
            name=BASE,
            forward=model.forward,
            runner=model_runner.decode_cuda_graph_runner,
            capture_bs=list(model_runner.decode_cuda_graph_capture_bs),
            module=None,
            sha256=None,
            capture_s=None,
        )
        self.variants = {BASE: base}
        self.active = BASE

    # ---- load / unload -------------------------------------------------

    def load(self, *, name, path, sha256, capture_bs=None):
        if name in self.variants:
            raise ValueError(f"variant {name!r} already loaded; unload it first")
        mr = self.model_runner
        model = mr.model
        module = _load_module(path=path, sha256=sha256, name=f"_hotswap_{name}_{sha256[:12]}")
        base = self.variants[BASE]
        make_forward = getattr(module, "make_forward", None)
        forward = make_forward(base.forward) if make_forward else base.forward
        if not callable(forward):
            raise TypeError("make_forward must return a callable")
        variant = Variant(
            name=name, forward=forward, runner=None, capture_bs=None,
            module=module, sha256=sha256, capture_s=None,
        )
        current = self.variants[self.active]
        current.revert(model)
        try:
            variant.apply(model)
            model.forward = forward
            t0 = time.perf_counter()
            variant.runner = _capture_side_runner(mr, capture_bs=capture_bs)
            torch.cuda.synchronize()
            variant.capture_s = round(time.perf_counter() - t0, 3)
            variant.capture_bs = list(variant.runner.capture_bs)
        finally:
            variant.revert(model)
            model.forward = current.forward
            current.apply(model)
        self.variants[name] = variant
        return variant.summary()

    def unload(self, name):
        if name == BASE:
            raise ValueError("cannot unload the base variant")
        if name == self.active:
            self.activate(BASE)
        variant = self.variants.pop(name)
        torch.cuda.synchronize()
        variant.runner.backend.cleanup()
        torch.cuda.synchronize()
        sys.modules.pop(variant.module.__name__, None)
        teardown = getattr(variant.module, "teardown", None)
        if teardown is not None:
            teardown()

    # ---- switching -----------------------------------------------------

    def activate(self, name):
        if name not in self.variants:
            raise KeyError(f"unknown variant {name!r}; loaded: {list(self.variants)}")
        mr = self.model_runner
        model = mr.model
        old = self.variants[self.active]
        new = self.variants[name]
        old.revert(model)
        new.apply(model)
        model.forward = new.forward
        mr.decode_cuda_graph_runner = new.runner
        mr.decode_cuda_graph_capture_bs = list(new.capture_bs)
        self.active = name

    def status(self):
        return {
            "active": self.active,
            "variants": [v.summary() for v in self.variants.values()],
        }


def _load_module(*, path, sha256, name):
    source = Path(path).read_bytes()
    if hashlib.sha256(source).hexdigest() != sha256:
        raise ValueError(f"{path} does not match sha256 {sha256}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(source, path, "exec"), module.__dict__)
    return module


@contextlib.contextmanager
def _patched(obj, attr, value):
    old = getattr(obj, attr)
    setattr(obj, attr, value)
    try:
        yield
    finally:
        setattr(obj, attr, old)


def _capture_side_runner(model_runner, *, capture_bs):
    """Capture a decode graph runner for the currently bound forward without
    releasing the runner the engine serves with."""
    from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
        capture_decode_graph,
    )
    from sglang.srt.runtime_context import get_exec

    decode_cfg = get_exec().graph.cuda_graph_config.decode
    base_bs = list(model_runner.decode_cuda_graph_capture_bs)
    bs = sorted(set(capture_bs)) if capture_bs else base_bs
    if not set(bs) <= set(base_bs):
        raise ValueError(f"capture_bs {bs} must be a subset of the base {base_bs}")
    attn = model_runner.attn_backend
    with contextlib.ExitStack() as stack:
        stack.enter_context(_patched(decode_cfg, "bs", bs))
        # Keep the attention metadata buffers the base graphs captured.
        stack.enter_context(
            _patched(attn, "init_cuda_graph_state", lambda *a, **k: None)
        )
        stack.enter_context(_custom_ar_copy_in())
        capture = capture_decode_graph(model_runner=model_runner)
    if capture.runner is None:
        raise RuntimeError("decode graph capture is disabled on this engine")
    return capture.runner


@contextlib.contextmanager
def _custom_ar_copy_in():
    """Reuse PR #53817's copy-in capture for custom all-reduce when available."""
    try:
        from sglang_forward_hot_reload import custom_allreduce
    except ImportError:
        yield
        return
    with custom_allreduce.copy_in():
        yield


def identity_forward(original):
    return functools.wraps(original)(lambda *a, **k: original(*a, **k))
