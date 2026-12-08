"""Reproduce PR #53817's forward hot reload on this box and measure it.

One warm Engine; for each candidate: swap (decode-graph recapture), check outputs
and decode latency, restore, check the baseline comes back bit-identical.

usage: python exp_demo.py --model M [--tp 1] [--max-bs 256] --out results/x.json
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ["SGLANG_FORWARD_HOT_RELOAD"] = "1"

T_IMPORT0 = time.perf_counter()
import sglang as sgl  # noqa: E402
import torch  # noqa: E402
from sglang_forward_hot_reload import hot_reload_forward, restore_forward  # noqa: E402

T_IMPORT = time.perf_counter() - T_IMPORT0
CAND = Path(__file__).resolve().parent / "candidates"
PROMPTS = [
    "The capital of France is",
    "Write the numbers from one to ten in words:",
    "A haiku about the ocean:",
    "def fibonacci(n):",
] * 8  # 32 requests


def greedy(engine, prompts=PROMPTS, n=32):
    outs = engine.generate(prompts, {"temperature": 0, "max_new_tokens": n})
    return [o["output_ids"] if "output_ids" in o else o["text"] for o in outs]


def decode_ms_per_step(engine, bs, steps=128, reps=3):
    """Wall time per decode step for a batch of bs, prefill subtracted."""
    prompts = [f"Count slowly: {i}," for i in range(bs)]
    sp_long = {"temperature": 0, "max_new_tokens": steps, "ignore_eos": True}
    sp_short = {"temperature": 0, "max_new_tokens": 1, "ignore_eos": True}
    engine.generate(prompts, sp_long)  # warm
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        engine.generate(prompts, sp_short)
        t1 = time.perf_counter()
        engine.generate(prompts, sp_long)
        t2 = time.perf_counter()
        best = min(best, ((t2 - t1) - (t1 - t0)) / (steps - 1) * 1e3)
    return round(best, 3)


def free_gib(engine):
    a = engine.server_args
    return [
        round(torch.cuda.mem_get_info(a.base_gpu_id + r)[0] / 2**30, 2)
        for r in range(a.tp_size)
    ]


def timed(fn, *a, **k):
    t0 = time.perf_counter()
    r = fn(*a, **k)
    return r, round(time.perf_counter() - t0, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-bs", type=int, default=None)
    ap.add_argument("--cycles", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = {"model": args.model, "tp": args.tp, "import_s": round(T_IMPORT, 1)}

    kw = dict(model_path=args.model, tp_size=args.tp, disable_prefill_cuda_graph=True)
    if args.max_bs:
        kw["cuda_graph_max_bs_decode"] = args.max_bs
    t0 = time.perf_counter()
    engine = sgl.Engine(**kw)
    res["engine_init_s"] = round(time.perf_counter() - t0, 1)
    res["capture_bs"] = engine.get_server_info().get("decode_cuda_graph_capture_bs")
    try:
        base = greedy(engine)
        res["baseline_reproducible"] = greedy(engine) == base
        res["decode_ms_base"] = {bs: decode_ms_per_step(engine, bs) for bs in (1, 32)}
        res["free_gib_start"] = free_gib(engine)

        runs = {}
        for cand in ("noop", "slow_decode", "perturb_norm", "check_gemm"):
            r = {}
            info, r["swap_s"] = timed(hot_reload_forward, engine, str(CAND / f"{cand}.py"))
            r["capture_s"] = info.get("capture_s")
            r["calls"] = info.get("calls")
            out = greedy(engine)
            r["same_tokens_as_base"] = out == base
            r["n_req_changed"] = sum(a != b for a, b in zip(out, base))
            if cand != "check_gemm":
                r["decode_ms"] = {bs: decode_ms_per_step(engine, bs) for bs in (1, 32)}
            info, r["restore_s"] = timed(restore_forward, engine)
            r["restore_capture_s"] = info.get("capture_s")
            r["base_back_bitexact"] = greedy(engine) == base
            if cand == "slow_decode":
                r["decode_ms_after_restore"] = {
                    bs: decode_ms_per_step(engine, bs) for bs in (1, 32)
                }
            runs[cand] = r
            print(cand, json.dumps(r), flush=True)
        res["candidates"] = runs

        cyc = []
        for i in range(args.cycles):
            _, s = timed(hot_reload_forward, engine, str(CAND / "noop.py"))
            _, rs = timed(restore_forward, engine)
            cyc.append({"swap_s": s, "restore_s": rs, "free_gib": free_gib(engine)})
        res["cycles"] = cyc
        res["base_after_cycles_bitexact"] = greedy(engine) == base
    finally:
        Path(args.out).write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        engine.shutdown()


if __name__ == "__main__":
    main()
