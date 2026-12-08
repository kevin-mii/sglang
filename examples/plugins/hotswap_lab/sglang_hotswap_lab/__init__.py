"""Hot-swap lab: resident model variants and millisecond A/B switching in one
running SGLang engine, for agents that evaluate many candidates end to end.

Opt-in with SGLANG_HOTSWAP_LAB=1. Control RPCs only (an AROUND hook on
``Scheduler.handle_rpc_request``, as in PR #53817); the serving path is not hooked.

    from sglang_hotswap_lab import load_variant, activate, unload_variant, status
    load_variant(engine, "rmsnorm_native", "cand.py", capture_bs=[1, 8, 32])
    activate(engine, "rmsnorm_native")  # ms, no capture
    ...
    activate(engine, "base")
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path

ENABLE_ENV = "SGLANG_HOTSWAP_LAB"
HOOK_TARGET = "sglang.srt.managers.scheduler.Scheduler.handle_rpc_request"
RPCS = ("hotswap_load", "hotswap_activate", "hotswap_unload", "hotswap_status")

logger = logging.getLogger(__name__)
_registered = False


def register() -> None:
    """``sglang.srt.plugins`` entry point."""
    global _registered
    if os.environ.get(ENABLE_ENV) != "1" or _registered:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(HOOK_TARGET, _rpc_hook, HookType.AROUND)
    _registered = True


# ---------------------------------------------------------------- scheduler side


def _table(scheduler):
    from .variants import VariantTable

    runner = scheduler.tp_worker.model_runner
    table = getattr(runner, "hotswap_variants", None)
    if table is None:
        table = runner.hotswap_variants = VariantTable(runner)
    return table


def _require_idle(scheduler):
    if not scheduler.is_fully_idle():
        raise RuntimeError("the engine is serving requests")


def _flush(scheduler):
    import torch

    if not scheduler.flush_cache(empty_cache=False):
        raise RuntimeError("could not flush the KV cache")
    torch.cuda.synchronize()


def _handle(scheduler, method, params):
    table = _table(scheduler)
    t0 = time.perf_counter()
    if method == "hotswap_status":
        out = table.status()
    elif method == "hotswap_load":
        _require_idle(scheduler)
        out = table.load(
            name=params["name"],
            path=params["path"],
            sha256=params["sha256"],
            capture_bs=params.get("capture_bs"),
        )
    elif method == "hotswap_activate":
        _require_idle(scheduler)
        t_flush = time.perf_counter()
        if params.get("flush", True):
            _flush(scheduler)
        t_switch = time.perf_counter()
        table.activate(params["name"])
        out = {
            "active": table.active,
            "flush_ms": round((t_switch - t_flush) * 1e3, 3),
            "switch_ms": round((time.perf_counter() - t_switch) * 1e3, 3),
        }
    elif method == "hotswap_unload":
        _require_idle(scheduler)
        table.unload(params["name"])
        out = table.status()
    else:
        raise ValueError(method)
    out["handler_s"] = round(time.perf_counter() - t0, 4)
    return out


def _rpc_hook(original, scheduler, recv_req):
    if recv_req.method not in RPCS:
        return original(scheduler, recv_req)
    import torch.distributed as dist
    from sglang.srt.managers import scheduler as scheduler_module
    from sglang.srt.managers.io_struct import RpcReqOutput

    params = dict(recv_req.parameters or {})
    status_dir = params.pop("status_dir", None)
    error = None
    try:
        out = _handle(scheduler, recv_req.method, params)
    except Exception as exc:  # reported to the caller on every rank
        logger.exception("hotswap RPC %s failed", recv_req.method)
        error = f"{type(exc).__name__}: {exc}"
        out = {"error": error}
    if status_dir is not None:
        rank = dist.get_rank(scheduler.tp_group.cpu_group)
        dest = Path(status_dir) / f"rank-{rank}.json"
        dest.with_suffix(".tmp").write_text(json.dumps(out))
        dest.with_suffix(".tmp").replace(dest)
    errors = scheduler_module.control_request_all_gather_object(error)
    errors = [e for e in dict.fromkeys(errors) if e is not None]
    return RpcReqOutput(success=not errors, message="; ".join(errors))


# ---------------------------------------------------------------- client side


def _call(engine, method, **params):
    with tempfile.TemporaryDirectory(prefix="hotswap-") as status:
        t0 = time.perf_counter()
        engine.collective_rpc(method, status_dir=status, **params)
        out = json.loads((Path(status) / "rank-0.json").read_text())
        out["rpc_s"] = round(time.perf_counter() - t0, 4)
        return out


def load_variant(engine, name, path, *, capture_bs=None, sha256=None):
    path = os.path.realpath(path)
    sha256 = sha256 or hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return _call(
        engine, "hotswap_load", name=name, path=path, sha256=sha256, capture_bs=capture_bs
    )


def activate(engine, name, *, flush=True):
    return _call(engine, "hotswap_activate", name=name, flush=flush)


def unload_variant(engine, name):
    return _call(engine, "hotswap_unload", name=name)


def status(engine):
    return _call(engine, "hotswap_status")
