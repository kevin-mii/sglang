"""Measure the hotswap_lab prototype: resident variants with ms switching.

usage: python exp_variants.py --model M [--tp 1] --out results/x.json
"""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

os.environ["SGLANG_HOTSWAP_LAB"] = "1"

import sglang as sgl  # noqa: E402
import torch  # noqa: E402
from sglang_hotswap_lab import activate, load_variant, status, unload_variant  # noqa: E402

sys_path = Path(__file__).parent
import sys  # noqa: E402

sys.path.insert(0, str(sys_path))
from exp_demo import PROMPTS, decode_ms_per_step, free_gib, greedy  # noqa: E402

CAND = Path(__file__).resolve().parent / "candidates"
SUB_BS = [1, 8, 32]


def logprob_drift(engine, ref):
    """Max |logprob| difference of the greedy tokens vs a reference run."""
    outs = engine.generate(
        PROMPTS[:4], {"temperature": 0, "max_new_tokens": 16}, return_logprob=True
    )
    lps = [[t[0] for t in o["meta_info"]["output_token_logprobs"]] for o in outs]
    if ref is None:
        return lps
    return max(abs(a - b) for x, y in zip(lps, ref) for a, b in zip(x, y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--ab-rounds", type=int, default=6)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = {"model": args.model, "tp": args.tp, "deterministic": args.deterministic}
    t0 = time.perf_counter()
    engine = sgl.Engine(
        model_path=args.model,
        tp_size=args.tp,
        disable_prefill_cuda_graph=True,
        enable_deterministic_inference=args.deterministic,
    )
    res["engine_init_s"] = round(time.perf_counter() - t0, 1)
    try:
        st = status(engine)
        res["base_capture_bs_n"] = len(st["variants"][0]["capture_bs"])
        base = greedy(engine)
        res["baseline_reproducible"] = greedy(engine) == base
        base_lp = logprob_drift(engine, None)
        res["decode_ms_base"] = {bs: decode_ms_per_step(engine, bs) for bs in (1, 8, 32)}
        mem0 = free_gib(engine)

        # 1. Capture cost vs number of batch sizes (partial recapture).
        loads = {}
        for name, file, bs in [
            ("noop_all", "v_noop.py", None),
            ("noop_1", "v_noop.py", [1]),
            ("noop_sub", "v_noop.py", SUB_BS),
            ("slow", "v_slow.py", SUB_BS),
            ("rmsnorm_native", "v_rmsnorm_native.py", SUB_BS),
        ]:
            before = free_gib(engine)
            r = load_variant(engine, name, str(CAND / file), capture_bs=bs)
            r["mem_gib"] = round(before[0] - free_gib(engine)[0], 3)
            loads[name] = r
            print("load", name, r, flush=True)
        res["loads"] = loads

        # 2. Correctness and perf of each variant, then base again.
        checks = {}
        for name in ("noop_all", "noop_sub", "slow", "rmsnorm_native", "base"):
            a = activate(engine, name)
            out = greedy(engine)
            checks[name] = {
                "activate": a,
                "same_tokens_as_base": out == base,
                "n_req_changed": sum(x != y for x, y in zip(out, base)),
                "max_logprob_drift": logprob_drift(engine, base_lp),
                "decode_ms": {bs: decode_ms_per_step(engine, bs) for bs in (1, 8, 32)},
            }
            print("check", name, checks[name], flush=True)
        res["checks"] = checks

        # 3. Switch latency.
        sw = []
        for i in range(20):
            sw.append(activate(engine, "slow" if i % 2 == 0 else "base"))
        res["switch"] = {
            k: {
                "median": statistics.median(s[k] for s in sw),
                "max": max(s[k] for s in sw),
            }
            for k in ("switch_ms", "flush_ms", "rpc_s")
        }

        # 4. Interleaved A/B: a known +delta (slow) and a null (noop_sub).
        ab = {}
        for name in ("slow", "noop_sub"):
            rows = []
            for _ in range(args.ab_rounds):
                for v in ("base", name):
                    activate(engine, v)
                    rows.append((v, decode_ms_per_step(engine, 8, reps=1)))
            a = [x for v, x in rows if v == "base"]
            b = [x for v, x in rows if v == name]
            ratios = [y / x for x, y in zip(a, b)]
            ab[name] = {
                "base_ms": a,
                "variant_ms": b,
                "ratio_median": round(statistics.median(ratios), 4),
                "ratio_min": round(min(ratios), 4),
                "ratio_max": round(max(ratios), 4),
            }
            print("ab", name, ab[name], flush=True)
        res["ab"] = ab

        # 5. Unload everything; memory and base must come back.
        activate(engine, "base")
        for name in list(loads):
            unload_variant(engine, name)
        torch.cuda.empty_cache()
        res["mem_free_gib_start"] = mem0
        res["mem_free_gib_after_unload"] = free_gib(engine)
        res["base_bitexact_at_end"] = greedy(engine) == base
    finally:
        Path(args.out).write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        engine.shutdown()


if __name__ == "__main__":
    main()
