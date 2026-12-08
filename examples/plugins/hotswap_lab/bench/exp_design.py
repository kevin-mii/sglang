"""Design-space costs on one warm engine (beyond the variant swap itself):

- new Triton kernel variant: first load (compile) vs a reload of the same source (cache)
- eager fallback: decode latency when a batch size has no captured graph
- weight swap: update_weights_from_disk of the same checkpoint (graphs stay valid)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["SGLANG_HOTSWAP_LAB"] = "1"

import sglang as sgl  # noqa: E402
from sglang_hotswap_lab import activate, load_variant, unload_variant  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from exp_demo import decode_ms_per_step, greedy  # noqa: E402

CAND = Path(__file__).resolve().parent / "candidates"


def triton_file(num_warps, tag):
    src = (CAND / "v_triton_rmsnorm.py").read_text()
    src = src.replace("BLOCK=BLOCK)", f"BLOCK=BLOCK, num_warps={num_warps})")
    p = CAND / "gen" / f"triton_rms_w{num_warps}_{tag}.py"
    p.parent.mkdir(exist_ok=True)
    p.write_text(src + f"\n# {tag}\n")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = {"model": args.model}
    engine = sgl.Engine(model_path=args.model, disable_prefill_cuda_graph=True)
    try:
        base = greedy(engine)
        res["decode_ms_base"] = {bs: decode_ms_per_step(engine, bs) for bs in (1, 8, 32)}

        # Triton: cold compile (fresh cache dir content: unique num_warps/tag) vs cached
        tag = str(int(time.time()))
        tri = {}
        for i, w in enumerate((4, 8)):
            p = triton_file(w, tag)
            r1 = load_variant(engine, f"tri_w{w}", str(p), capture_bs=[1, 8, 32])
            unload_variant(engine, f"tri_w{w}")
            r2 = load_variant(engine, f"tri_w{w}", str(p), capture_bs=[1, 8, 32])
            activate(engine, f"tri_w{w}")
            out = greedy(engine)
            tri[f"w{w}"] = {
                "first_load_s": r1["rpc_s"],
                "reload_s": r2["rpc_s"],
                "n_req_changed_vs_base": sum(a != b for a, b in zip(out, base)),
                "decode_ms": {bs: decode_ms_per_step(engine, bs) for bs in (1, 8, 32)},
            }
            activate(engine, "base")
            print("triton", w, tri[f"w{w}"], flush=True)
        res["triton"] = tri

        # Eager fallback: bs=8 and bs=32 have no graph in a variant captured for bs=1 only
        load_variant(engine, "noop_1", str(CAND / "v_noop.py"), capture_bs=[1])
        activate(engine, "noop_1")
        res["eager_decode_ms"] = {bs: decode_ms_per_step(engine, bs) for bs in (1, 8, 32)}
        activate(engine, "base")
        print("eager", res["eager_decode_ms"], flush=True)

        # Weight swap: reload the same checkpoint in place
        t0 = time.perf_counter()
        ok = engine.update_weights_from_disk(args.model)
        res["update_weights_from_disk_s"] = round(time.perf_counter() - t0, 2)
        res["update_weights_ok"] = str(ok)[:200]
        out = greedy(engine)
        res["after_weight_reload_n_req_changed"] = sum(a != b for a, b in zip(out, base))
        res["decode_ms_after_weight_reload"] = {
            bs: decode_ms_per_step(engine, bs) for bs in (1, 8, 32)
        }
    finally:
        Path(args.out).write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        engine.shutdown()


if __name__ == "__main__":
    main()
