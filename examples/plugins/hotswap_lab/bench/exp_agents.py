"""Many agents, one engine: each agent thread submits its own candidate over HTTP to
the hotswap_lab admin server, an output check and an A/B timing job, and waits.
A late high-priority job measures how quickly the queue serves an urgent request.

usage: python exp_agents.py --url http://127.0.0.1:31000 --agents 16 --out x.json
"""

import argparse
import json
import threading
import time
from pathlib import Path

import requests

CAND = Path(__file__).resolve().parent / "candidates"


def candidate_for(i, tag):
    """Agent i's candidate: a sweep over Triton RMSNorm launch configs, plus controls."""
    kinds = ["triton", "triton", "triton", "noop", "slow", "rmsnorm_native"]
    kind = kinds[i % len(kinds)]
    if kind == "triton":
        warps = [1, 2, 4, 8, 16][i % 5]
        src = (CAND / "v_triton_rmsnorm.py").read_text()
        src = src.replace("BLOCK=BLOCK)", f"BLOCK=BLOCK, num_warps={warps})")
        p = CAND / "gen" / f"agent{i}_{tag}.py"
        p.parent.mkdir(exist_ok=True)
        p.write_text(src + f"\n# agent {i} {tag}\n")
        return f"agent{i}_triton_w{warps}", p
    return f"agent{i}_{kind}", CAND / f"v_{kind}.py"


def agent(url, i, tag, out, rounds):
    name, path = candidate_for(i, tag)
    t0 = time.time()
    ids = []
    for spec in (
        {"kind": "outputs", "max_new_tokens": 32},
        {"kind": "ab_timing", "bs": 8, "steps": 64, "rounds": rounds},
    ):
        spec.update(agent=f"agent{i}", variant=name, path=str(path), capture_bs=[1, 8, 32])
        ids.append(requests.post(f"{url}/experiments", json=spec).json()["id"])
    res = [requests.get(f"{url}/experiments/{j}", params={"wait": 1}).json() for j in ids]
    out[i] = {"variant": name, "wall_s": round(time.time() - t0, 2), "jobs": res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:31000")
    ap.add_argument("--agents", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tag = str(int(time.time()))
    out = {}
    t0 = time.time()
    threads = [
        threading.Thread(target=agent, args=(args.url, i, tag, out, args.rounds))
        for i in range(args.agents)
    ]
    for t in threads:
        t.start()
        time.sleep(0.05)
    # An urgent job arrives while the queue is busy.
    time.sleep(10)
    urgent_t = time.time()
    jid = requests.post(
        f"{args.url}/experiments",
        json={"kind": "outputs", "variant": "base", "priority": 0, "agent": "urgent"},
    ).json()["id"]
    urgent = requests.get(f"{args.url}/experiments/{jid}", params={"wait": 1}).json()
    urgent["latency_s"] = round(time.time() - urgent_t, 2)
    for t in threads:
        t.join()
    wall = time.time() - t0
    status = requests.get(f"{args.url}/hotswap/status").json()
    res = {
        "agents": args.agents,
        "rounds": args.rounds,
        "total_wall_s": round(wall, 1),
        "experiments": 2 * args.agents,
        "urgent": urgent,
        "queue": status["queue"],
        "per_agent": out,
    }
    Path(args.out).write_text(json.dumps(res, indent=1))
    summary = {
        k: res[k] for k in ("agents", "total_wall_s", "experiments")
    } | {"urgent_latency_s": urgent["latency_s"], "queue_stats": status["queue"]["stats"]}
    print(json.dumps(summary, indent=1))
    for i, a in sorted(out.items()):
        o, t = a["jobs"]
        print(
            a["variant"],
            "wall", a["wall_s"],
            "| outputs:", o["state"], o["result"].get("n_tokens_differ_from_base"),
            round(o["result"].get("max_logprob_drift") or 0, 4), o["error"] or "",
            "| ab:", t["state"], t["result"].get("ratio_median"),
            t["result"].get("ratio_min"), t["result"].get("ratio_max"), t["error"] or "",
        )


if __name__ == "__main__":
    main()
