# Hot swapping inside a running SGLang engine for agentic end-to-end search

*Study and prototype, 2026-12-08. MI350X × 8 (`mi350x-radixark-3`), ROCm 10.0.0, torch 2.11, SGLang `994642fbc8` (main) plus the plugin from sgl-project/sglang#53817. Branch `hotswap-study` in the worktree `/workspace/sglang-hotswap`. Raw results are in `/workspace/hotswap/results/`.*

## TL;DR

- **The demo (#53817) reproduces on MI350X.** It swaps a trusted candidate's `model.forward` into a warm engine and recaptures all decode graphs. On Qwen3-30B-A3B at TP1 a swap takes 19.7 s, against 55 s for a warm server restart and 233 s for the first, cold restart. Its GEMM-checking candidate covered 2 GEMMs × 54 batch sizes with one swap and one pass of traffic (30,144 calls, each checked three ways) in about 54 s. Restarting once per case would have taken about 1.6 h, so the swap was **about 110× faster**.
- **The demo's swap cost is almost all graph capture**, and capture time grows with the number of batch sizes (52 by default). Capturing only the batch sizes an experiment measures brings a swap down to **0.7–1.8 s** on 30B (1–3 batch sizes) and **1.6–4.9 s** on Qwen3-235B-A22B-FP8 at TP4, against a 102 s warm restart there.
- **Prototype (`hotswap_lab` plugin): resident variants.** Each candidate's graphs are captured once, next to the base graphs. After that, switching between variants is a pointer swap plus a KV flush: **about 1.5 ms per RPC, median 6 µs for the swap itself**. That makes interleaved A/B/A/B measurement essentially free, and that is how agents get clean numbers.
- **Correctness:** with `--enable-deterministic-inference`, the base outputs come back **bit-identical** after any number of variant loads, switches and unloads, at TP1 and TP2. Variants with identical math (no-op, or extra work whose result is dropped) also produce bit-identical tokens and logprobs. Variants that change numerics show up as "not bit-exact", which proves the outputs changed, **not that they are correct**: a correct kernel with a different reduction order (Triton RMSNorm, max Δlogprob 0.46–0.64) and a buggy one look alike at this level. Kernel correctness needs an op-level reference (like the GEMM checker's fp32 comparison) or an accuracy eval (§7).
- **A/B resolution:** the null A/B (base vs an identical variant) has a median ratio of 0.996–1.000 with a band of about ±1.5% over 6 interleaved rounds. A known +40–70% slowdown is measured to within ±1%. Without deterministic mode, the base itself is **not** reproducible run to run on this stack (the o_proj GEMM is nondeterministic at 20 batch sizes), so output-level A/B needs deterministic mode.
- **Many agents, one engine:** 16 agents each submitted their own candidate through the admin HTTP endpoint (a Triton RMSNorm sweep plus controls). That was 32 experiments: an output check and a 4-round A/B timing for each agent. The queue finished them in **157 s on one GPU, 9.8 s per agent including the load**. Restarting for every candidate would cost at least 16 × 55 s = 880 s of setup alone. With 1–2 s setups, **measurement time, not setup time, becomes the limit**.
- **Proposal:** two small Core APIs and one engine mode. (1) Capture a decode graph set for a given forward and set of batch sizes without releasing the current one, and bind it later. (2) A stable, gated control-RPC extension point. (3) An "experiment mode" that reserves memory for variants and serializes experiments. The full proposal is in §8.

---

## 1. What the demo in #53817 does

The PR adds an opt-in plugin, `examples/plugins/forward_hot_reload`, with no Core changes:

- **Unit swapped:** the model runner's `model.forward`, replaced by a trusted candidate module's `make_forward(original)`. Candidates can do anything at Python level inside that call: wrap `quant_method`s (the GEMM checker in the [comment](https://github.com/sgl-project/sglang/pull/53817#issuecomment-7509315814)), re-pin an op's kernel, or add hooks. Weights and KV allocators stay resident. A parameter-layout guard refuses candidates that move weights.
- **How:** a `HookRegistry` AROUND hook on `Scheduler.handle_rpc_request` adds two control RPCs. On every TP rank, the swap runs a preflight (idle engine, agreement across ranks), flushes the KV cache, rebinds `model.forward`, and calls `ModelRunner.recapture_decode_cuda_graph()`. If capture fails, it rolls back. Custom all-reduce captures in "copy-in" mode so that repeated recaptures don't overflow aiter's rank-data table. BREAKABLE prefill graphs are optional and experimental.
- **What it measures:** swap and restore latency, flat free memory across cycles, greedy-token equality, and the per-rank number of capture and eager calls, so you can see whether the candidate actually ran. The PR's kernel-agent study: an end-to-end evaluation cycle took 18–24 s hot against 228–344 s cold on DeepSeek-V4.1-Flash. The comment's GEMM checker covered 216 (GEMM, M) cases with one swap.

### Reproduction on this box (Qwen3-30B-A3B-Instruct-2507, bf16, TP1)

`scripts/exp_demo.py` → `results/demo_q30b_tp1.json`

| | Swap | Restore | Decode ms/step bs1 / bs32 |
|---|---:|---:|---:|
| Baseline (graphs captured at startup) | | | 4.12 / 7.30 |
| No-op candidate | 19.7 s | 19.6 s | 4.11 / 7.40 |
| +20 GEMMs (4096²) per forward | 22.2 s | 19.6 s | 6.54 / 9.74 → **4.10 / 7.33 after restore** |
| RMSNorm pinned to `forward_native` | 22.8 s | 19.6 s | 8.30 / 9.89 |
| GEMM checker (from the PR comment) | 33.5 s | 19.6 s | – |
| 5 more no-op swap/restore cycles | 19.5–19.8 s | 19.5–19.7 s | free memory flat at 2.05 GiB |
| **Full server restart (warm caches) / first cold start** | **55.4 s / 233 s** | | |

GEMM checker findings on Qwen3-30B-A3B (bf16, MI350X; the MoE layers have no dense `gate_up_proj`/`down_proj`):

| GEMM | calls checked | rel. error vs fp32 | batch-variant at | nondeterministic at |
|---|---:|---:|---|---|
| qkv_proj | 15,072 | 0.002 | 25 of 54 M (all M ≥ 104) | none |
| o_proj | 15,072 | 0.006 | 51 of 54 M (M ≥ 5) | **20 of 54 M** (5, 8, 12, 16, 24, 32, …) |

The o_proj result explains a finding that matters for everything below: **without `--enable-deterministic-inference`, the unmodified engine does not repeat its greedy tokens run to run** (9–17 of 32 requests differ). That is why the "same tokens as base" columns in the demo run read false even for the no-op.

## 2. The cost structure of a swap

Phase costs on this box, per change, with the model, weights and KV pool resident:

| Path | Qwen3-30B-A3B TP1 | Qwen3-235B-A22B-FP8 TP4 | Notes |
|---|---:|---:|---|
| First (cold) server start | 233 s | 154 s | aiter JIT builds of `.so` modules (hipcc) dominate; once per image/shape |
| Warm server start (everything cached) | 55.4 s | 101.8 s | of which weights 7.7 s / 18.2 s, decode capture **23.7 s / 53.9 s** |
| `update_weights_from_disk` (same checkpoint, in place) | 7.9 s | – | **no recapture needed**: graphs read weights by address; decode ms unchanged |
| Demo swap: rebind + recapture all 52 decode bs | 19.3–19.7 s | 47.1 s | default (non-deterministic) mode |
| … same, deterministic mode | 6.1 s (TP1), 7.0 s (TP2) | – | the default mode's per-shape GEMM/MoE tuning lookups make each bs about 3× costlier |
| Capture 3 bs `[1, 8, 32]` (prototype) | 0.9–3.4 s | 3.2–4.9 s | about 0.9 s floor + 0.3 s per bs + the candidate's own warm-up |
| Capture 1 bs `[1]` | 0.67–0.95 s | 1.6 s | |
| New Triton kernel compile (RMSNorm, fresh cache) | 0.44 s first / 0.03 s next config | – | small Triton kernels are negligible; large GEMM/MoE kernels cost more |
| hipcc-compiled extension (aiter JIT module) | tens of s to minutes | | must be kept off the engine's critical path (see §6) |
| **Switch between resident variants (prototype)** | **1.5 ms RPC (median 6 µs swap + 0.1 ms flush)** | **1.4 ms** | no capture, no free |
| Eager (no graph) decode for an uncaptured bs | bs8: 38.1 ms vs 5.6 ms graph | | **6.8× slower: never time eager paths** |

**What forces a graph recapture?** Anything that changes the sequence of kernel launches, their arguments, or the addresses they read:

- a different kernel or op path (`_forward_method` pin, Triton/aiter config, `set_fused_op_backend`, a wrapped `quant_method`);
- any new tensor allocated inside the forward (a new buffer address);
- a different shape set;
- a weight tensor that is *replaced* rather than copied into.

Copying new weights in place (`update_weights_from_disk`, RL weight sync) does not force a recapture. Neither does any Python-level change that only touches eager paths, such as eager prefill with `--disable-prefill-cuda-graph`, which is what the demo and the prototype both use.

**How fast can only the affected graphs be recaptured?** In today's SGLang, a decode graph is one monolithic graph per batch size covering every layer. So "affected" can only mean "which batch sizes", not "which layer", and a kernel change in any one layer touches every decode graph. The lever that works today is to **capture only the batch sizes the experiment measures**. That takes a swap from 19–47 s down to 1–5 s. Making it finer still, per layer, would need piecewise or BREAKABLE decode graphs split at layer boundaries, so that only the segments containing the changed op are recaptured. SGLang has the machinery for prefill (BREAKABLE, `tc_piecewise`), but the extra graph launches cost decode latency. This study did not build it; it is listed in §8 as future work.

## 3. Design space for live swapping

| Granularity | Mechanism | Swap cost | Graph impact | Isolation risk | Verdict |
|---|---|---|---|---|---|
| Whole forward | `model.forward = make_forward(orig)` (demo) | rebind + capture | all decode graphs | candidate's side effects survive unless torn down | the right outer unit; keep |
| One op's kernel | pin `op._forward_method`, or `set_fused_op_backend` | rebind + capture | every graph containing the op (all decode bs today) | process-wide patch → must be scoped (apply/revert) | most common agent change; supported by the prototype protocol |
| A layer's linear method | wrap `layer.quant_method` (GEMM checker) | rebind + capture | same | same | works; good for instrumentation |
| New JIT kernel (Triton) | candidate module defines and launches it | compile (0.03–0.5 s small) + capture | same | Triton cache is shared but keyed by source | fine |
| New HIP/CK extension | `torch.ops.load_library` of a new `.so` | hipcc build (minutes) + capture | same | a `.so` cannot be unloaded; use unique symbol names | build out of process |
| Weights (full, same layout) | `update_weights_from_disk` / from tensor | 7.9 s (61 GB, page cache) | none | in place: the base weights are gone unless reloaded | ok for one-off weight experiments |
| Adapters | LoRA load/unload (`--enable-lora`) | seconds | LoRA graphs are designed to be adapter-agnostic | per-request routing exists already | not measured on this MoE |
| Server config (attention backend, chunked prefill, PD, EP, mem-fraction) | – | – | – | – | needs a restart; out of scope |

## 4. Prototype: `hotswap_lab` (resident variants + experiment queue)

Code in `examples/plugins/hotswap_lab/` on branch `hotswap-study` (plugin only, **no SGLang Core changes**):

- `variants.py` — `VariantTable` per model runner. `load(name, path, sha256, capture_bs)` imports a trusted candidate (SHA-pinned) and builds its forward. It applies the candidate's patches and captures a **side** decode-graph runner for the chosen batch sizes, without releasing the serving runner, then reverts the patches. `activate(name)` reverts the old variant's patches, applies the new ones, rebinds `model.forward`, and sets `model_runner.decode_cuda_graph_runner`. That is all; it involves no capture and no free. `unload(name)` releases that variant's graphs.
- Candidate protocol (backwards-compatible with the demo): `make_forward(original)` (optional) and `apply(model)` / `revert(model)` (optional) for process-wide patches. Patches are live only while the variant is active. Its captured graphs keep their kernels regardless.
- `__init__.py` — four namespaced control RPCs (`hotswap_load|activate|unload|status`) via the same `HookRegistry` AROUND hook as the demo. Every switch requires an idle scheduler and flushes the prefix cache.
- `experiment_queue.py` — a single-executor queue: priority first, then "already active" > "resident" > the oldest job. A/B timing jobs are time-sliced so an urgent job can run between slices. Resident variants are capped with LRU eviction. A variant name submitted with new source is replaced. Job kinds: `outputs` (tokens and logprobs vs base) and `ab_timing` (interleaved base/variant decode ms/step).
- `server.py` — the admin HTTP endpoint: `python -m sglang_hotswap_lab.server --port 31000 <server args>`, exposing `POST /hotswap/variants`, `POST /hotswap/activate`, `DELETE /hotswap/variants/{name}`, `GET /hotswap/status`, `POST /experiments`, `GET /experiments/{id}?wait=1` and `POST /generate`.
- Tests: `tests/test_experiment_queue.py` (6 CPU tests: priority vs slices, locality, LRU, replacement, errors) and `tests/test_variants_e2e.py`. The GPU test (Qwen3-0.6B, deterministic) passes. It loads a no-op variant and a logit-forcing variant, alternates base/noop/perturb three times, and unloads while active. The base comes back bit-identical, and the perturbed variant's graphs really do run (every output token is 0).

**One non-obvious hazard the prototype has to handle:** building a second decode runner calls `attn_backend.init_cuda_graph_state()`. On the aiter backend (and others), that *reallocates* the attention metadata buffers (`cuda_graph_kv_last_page_len`, indptrs, …). The base graphs captured the old addresses, but replays fill the new ones, so the base would silently read stale metadata. The demo never hits this, because it frees the old runner first. The prototype skips `init_cuda_graph_state` for side captures, so every variant shares the base's metadata buffers. Static input buffers are already shared by `share_input_buffer`. Both are refilled before each replay, and replays are serial, so sharing is safe. This is the main thing a Core API should make explicit (§8).

### Measurements (`scripts/exp_variants.py`)

Qwen3-30B-A3B. Every variant captured `[1, 8, 32]` except `noop_all` (all 52 bs). Decode ms/step at bs 1 / 8 / 32.

| | Default mode, TP1 | Deterministic, TP1 | Deterministic, TP2 |
|---|---|---|---|
| Engine start | 54.3 s | 44.4 s | 48.7 s |
| Base reproducible run to run | **no** | yes | yes |
| Load `noop_all` (52 bs) / `noop_sub` (3 bs) / `noop_1` | 19.3 / 1.6 / 0.95 s | 6.1 / 0.88 / 0.67 s | 7.0 / 0.94 / 0.69 s |
| Load `slow` / `rmsnorm_native` (3 bs) | 3.4 / 1.8 s | 1.1 / 1.2 s | 0.95 / 1.1 s |
| Graph memory per variant (3 bs / 52 bs) | 0.02 / 0.27 GiB | ≈0 / ≈0 GiB | ≈0 GiB |
| Switch: RPC / swap / flush (median of 20) | 0.4 ms / 5 µs / 0.09 ms | 0.4 ms / 5 µs / 0.1 ms | 1.0 ms / 6 µs / 0.11 ms |
| noop variants: tokens & logprobs vs base | noise (base itself varies) | **bit-identical** | **bit-identical** |
| `slow` (dropped extra GEMMs): tokens | noise | **bit-identical**, 7.6 → 12.1 ms | **bit-identical** |
| `rmsnorm_native`: tokens | noise | 16/32 requests differ, max Δlogprob 0.10 | 8/32 differ, 0.096 |
| Base after all variants and switches | – | **bit-identical** | **bit-identical** |
| A/B null (noop vs base, 6 rounds, bs 8) | 0.996 [0.983, 1.002] | 0.999 [0.985, 1.003] | 1.000 [0.998, 1.003] |
| A/B known slowdown (`slow`) | 1.41 [1.40, 1.43] | 1.61 [1.60, 1.61] | 1.71 [1.53, 1.75] |
| Free memory start → after unloading all | 2.56 → 2.08 GiB | 10.99 → 10.87 GiB | 14.53 → 13.99 GiB |

Qwen3-235B-A22B-Instruct-2507-FP8, TP4, default mode (`results/variants_q235b_tp4.json`). This uses default server flags plus `--disable-prefill-cuda-graph`; the cookbook has no MI350X recipe for this model.

| Engine start | Load all 52 bs | Load 3 bs (noop / slow / rmsnorm) | Switch RPC | Base decode bs 1/8/32 | A/B null | A/B slow |
|---:|---:|---:|---:|---|---|---|
| 101 s | 47.1 s | 3.2 / 4.9 / 3.6 s | 1.4 ms | 7.87 / 11.0 / 12.9 ms | 1.011 [0.996, 1.016] | 1.24 [1.22, 1.38] |

### Many agents on one engine (`scripts/exp_agents.py`, admin HTTP server, Qwen3-30B-A3B TP1)

16 agent threads each submit their own candidate: Triton RMSNorm with num_warps ∈ {1, 2, 4, 8, 16}, no-op, slow, or native RMSNorm. Each agent's candidate gets an `outputs` job and a 4-round `ab_timing` job (bs 8, 64 steps). An urgent priority-0 job arrives after 10 s. `max_resident = 8`.

| | Default mode | Deterministic mode |
|---|---:|---:|
| 32 experiments, wall | 157 s | 183 s |
| Loads / total load time | 16 / 29.1 s | 16 / 20.9 s |
| Switches / evictions | 144 / 8 | 145 / 8 |
| Median job run time | 5.5 s | 5.6 s |
| Urgent job latency (waits for at most one slice) | 1.2 s | 0.75 s |
| noop / slow `outputs`: tokens that differ from base | 2–3 of 4 (noise) | **0 of 4** (all 6 agents) |
| Triton / native RMSNorm `outputs` | noise | 1–2 of 4 differ, Δlogprob 0.46–0.64 (real numerics change) |
| A/B: slow / native RMSNorm / noop / Triton | 1.44 / 1.49 / 1.00 / 0.99–1.01 | 1.65 / 1.51 / 1.00 / 0.99–1.00 |

The same 16 candidates with one restart each would cost at least 16 × 55 s = 880 s of setup before any measurement. With the demo's full recapture, they would cost 16 × 19.5 s = 312 s. With resident variants, setup is 21–29 s in total, and the 157–183 s wall is mostly the measurements the agents asked for.

## 5. Isolation: what keeps variants from corrupting each other

| Shared state | Risk | Prototype handling | Remaining risk |
|---|---|---|---|
| KV cache / radix prefix cache | variant B reads KV written by variant A | flush on every switch (0.1 ms when small) | a warm-prefix workload must re-prefill after a switch: measure with that in mind, or salt the cache per variant (`extra_key`) instead of flushing |
| Attention graph metadata buffers | reallocation orphans the captured graphs | side captures skip `init_cuda_graph_state`; all variants share it | depends on the backend's `init_cuda_graph_state` being the only allocator; needs a Core contract |
| Static input / logits buffers | none if serial | already pooled by name and size | – |
| Graph memory pool | the variant's private allocations reuse pool blocks | graphs replay serially; outputs are consumed before the next replay | memory not returned to the driver after unload (0.1–0.5 GiB in the caching allocator); repeated load/unload not soak-tested past ~25 cycles |
| Process-wide Python patches | variant A's patch leaks into B's eager prefill | `apply` / `revert` around activation and capture | trusted-code contract only; adopt the demo's `ProcessStateGuard` |
| Custom all-reduce IPC registration | rank-data table overflow | reuses the demo's copy-in capture | TP2 tested; TP4 only through the 235B run. Copy-in graphs are probably about 1% slower than registered ones at TP4+ (see §7) |
| Triton / aiter on-disk caches | stale or colliding builds | Triton keys by source; aiter by module name | a `.so` can't be unloaded: give each candidate build a unique name |
| GPU faults | a bad kernel kills the engine | none | run untrusted or unstable kernels in a separate evaluation engine (as the demo notes) |

## 6. Scheduling many agents' experiments

The prototype queue works, and it shows the right shape:

1. **Admission = load.** Capture the candidate's graphs for its declared batch sizes, once (1–5 s). Keep up to N variants resident, with LRU eviction. In "experiment mode" the engine should leave memory for this: the default `--mem-fraction-static` leaves only 2–4 GiB free at TP1, which still fits about 100 three-bs variants of the no-op kind but not candidates with big buffers.
2. **Execution is exclusive and short.** Timing jobs run alone, alternating base and variant on the same engine and state: ABAB with ms switches. A long job is sliced so priority jobs can cut in (1.2 s worst wait measured).
3. **Batch by variant, not by agent.** Picking "already active" first reduces switches. Switches are cheap now, so this matters more once cache salting replaces flushing.
4. **Compile off the critical path.** Agents' hipcc/CK builds (minutes on the cold path here) should run in a CPU-side build pool (192 cores) and enter the engine only as a finished `.so` or Python module. The engine queue should never wait on a compiler.
5. **Scale out by engines, not nodes.** One 30B-class engine per GPU gives 8 queues per node, and one TP4 engine for 235B gives 2. In the "1000 agents vs 2000 nodes" framing, the unit of sandboxing becomes a *variant in a shared engine* (1–5 s and MBs of graph memory) instead of a *node running its own server* (55–100+ s and the whole GPU). Measured throughput: about 11 s of engine time per agent-candidate (load + output check + 4 A/B rounds), so **about 330 candidate evaluations per hour per 30B engine**, against about 55 per hour with restart-per-candidate and the same measurement. That is about 6× with this measurement budget, and up to about 40× when the measurement is short.

## 7. Where determinism and A/B comparability break

- **The non-deterministic base (default mode).** The o_proj GEMM gives different bits at 20 batch sizes, and qkv_proj and o_proj are batch-variant at most batch sizes. Output equality vs base is meaningless without `--enable-deterministic-inference`, which costs +37% decode at bs 1 here (5.6 vs 4.1 ms). Recommended split: **numerics/correctness experiments in deterministic mode, perf experiments in default mode, never mixed**. The output-check job should report its own base-vs-base noise floor in default mode.
- **Recaptured graphs vs startup graphs (copy-in custom all-reduce).** At TP4 on Qwen3-235B-FP8, an unchanged variant measured a median 1.011× (band 0.996–1.016) against the base. The variant's graphs were captured with the demo's copy-in mode for custom all-reduce; the base kept its startup graphs, which use registered buffers. At TP1 (no custom all-reduce) the same null A/B read 0.996, and at TP2 1.000. An independent evaluation of #53817 on MI355X saw the same thing: on M4 at TP8+DCP8 c48, every recaptured engine was about 1% slower per verify step than a freshly started one (12.83–12.91 vs 12.59–12.77 ms over three starts), including after restoring the original forward. So **the baseline for an A/B must itself be recaptured** (a no-op variant, or the restored original), never the startup graphs. That the cost comes from copy-in is a hypothesis: neither study compared copy-in and registered capture directly at TP4+.
- **Output checks detect change, not correctness.** In deterministic mode, any numerics change breaks bit-exactness, whether the new kernel is right or wrong. In default mode the run-to-run noise is larger than many real errors: base vs base already drifts 0.27 (30B) and 0.52 (235B) in max logprob here. The independent evaluation measured a mean prefill-logprob noise of 0.17 on M4 and 0.046 on Kimi K3.1, with a deliberate 1.6% embedding perturbation inside that noise. Gate candidates on op-level reference tests (like the GEMM checker's fp32 comparison) or an accuracy eval; use the engine-level output check only as a smoke test.
- **Make sure the candidate hits the hot path.** Whether replacing a module changes anything depends on the model. On Qwen3-30B, RMSNorm is a standalone module, and pinning it to `forward_native` doubled bs1 decode time. On models whose hot path is fused (M4, Kimi K3.1 in the independent evaluation), replacing the RMSNorm module changed nothing. Use the per-rank call counts and a known-slow control candidate to confirm the change is live before trusting a "no difference" result.
- **Batch-size coverage.** A variant only has graphs for its declared batch sizes. Other batch sizes pad up to the next captured one, or above the largest fall back to eager, which is 6.8× slower. Timings must be taken at captured batch sizes; the queue should refuse or flag the rest.
- **Shared-engine drift.** Clocks, thermals and allocator state drift over minutes. Measure interleaved ABAB (the queue does) and report ratio bands, not single numbers. The null band here was ±1.5% at 4–6 rounds.
- **Prefix-cache state.** Flushing on each switch makes A and B both start cold. That is fair, but it is not the production regime. A cache-salted mode would keep each variant's cache warm.
- **Prefill is eager in this setup.** `--disable-prefill-cuda-graph` is required, as in the demo. Prefill timings are therefore eager timings, and prefill graph recapture is the demo's experimental BREAKABLE path.
- **Speculative decoding, DP attention and PP are untested.** Draft graphs are not recaptured (the same limit as the demo).

## 8. Proposal for maintainers (for Jin and Jinwei)

**Goal:** make "evaluate a candidate change end to end on a warm engine" a first-class, safe development facility. Agent-driven kernel and numerics work then costs seconds per candidate instead of a restart, and one GPU serves many agents.

1. **Core API: side graph sets.** `ModelRunner.capture_decode_graph_set(capture_bs) -> GraphSet` captures for the currently bound forward without releasing the serving set. `ModelRunner.bind_decode_graph_set(set)` and `release_decode_graph_set(set)` bind and free it. Make `init_cuda_graph_state` idempotent, allocating once at the engine's max bs and never reallocating on a later capture, *or* document it as part of the graph-set contract. This replaces the prototype's monkeypatching of `cuda_graph_config.decode.bs` and `attn_backend.init_cuda_graph_state`. It also subsumes the demo's question 2, since BREAKABLE prefill sets could follow the same pattern.
2. **A stable control-RPC extension point** (the demo's question 1). Plugins register named control RPCs with a declared "requires idle" flag, run on all TP ranks with built-in result gathering, and return payloads through `RpcReqOutput` instead of temp files. The HTTP surface is `POST /collective_rpc` behind `--enable-dev-control-rpc` plus an admin token, off by default.
3. **An experiment mode** (`--dev-experiment-mode`): reserve X GiB for variant graphs, fix the capture bs set, enable cache salting per variant, and serialize timing jobs. The queue itself can stay a plugin.
4. **Follow-ups worth measuring:**
   - Variant-tagged requests batched like LoRA. This would let correctness-only experiments of different variants share an engine without switches.
   - Layer-segmented decode graphs, so only the segments containing the changed op are recaptured. Measure the decode-latency tax first.
   - Adopting the demo's `ProcessStateGuard`, rollback and build deadline in the variant path.
5. **Scope and safety:** trusted code only, single node, development only. When the engine stops itself deliberately (state it can no longer trust), the caller must get an error instead of hanging: today `Engine.collective_rpc` waits forever (reported by the independent evaluation for #53817; the prototype has the same gap), so control RPCs need a timeout and a dead-scheduler check. A GPU fault is not recoverable in-process, so stability-risky candidates go to a separate evaluation engine.

**Open questions for discussion:**
- Is a monolithic graph per bs (today) or a segmented graph the long-term unit?
- Should experiment mode be a Core flag or remain a plugin, given HookRegistry semantics stability?
- How much of this could the RL weight-sync path reuse? It already updates weights in place without recapture.

## 9. Reproduce

```bash
source /workspace/hotswap/env.sh   # PID 1's env, minus secrets: ROCm paths, HF_HOME, aiter flags
cd /workspace/sglang-hotswap && pip install --no-deps --no-build-isolation -e examples/plugins/forward_hot_reload -e examples/plugins/hotswap_lab
B=examples/plugins/hotswap_lab/bench
HIP_VISIBLE_DEVICES=0 python $B/exp_demo.py --model Qwen/Qwen3-30B-A3B-Instruct-2507 --out demo.json          # §1
HIP_VISIBLE_DEVICES=0 python $B/exp_variants.py [--deterministic] [--tp N] --model ... --out variants.json      # §4
HIP_VISIBLE_DEVICES=0 python $B/exp_design.py --model ... --out design.json                                     # §2
HIP_VISIBLE_DEVICES=0 python -m sglang_hotswap_lab.server --port 31000 --model-path ... --disable-prefill-cuda-graph [--enable-deterministic-inference] &
python $B/exp_agents.py --url http://127.0.0.1:31000 --agents 16 --out agents.json                               # §4
bash $B/restart_bench.sh 0 30010 Qwen/Qwen3-30B-A3B-Instruct-2507 tag --disable-prefill-cuda-graph               # restart baseline
python -m pytest examples/plugins/hotswap_lab/tests -q                                                           # CPU + GPU tests
```

The bench scripts write to `/workspace/hotswap/results/` paths when given them, and the candidates live in `bench/candidates/`. Run notes: GPU use on this box was checked with `rocm-smi` before each run; nothing else was using it. HF downloads were anonymous. Nothing was pushed or posted upstream.
