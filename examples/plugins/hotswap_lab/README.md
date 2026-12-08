# hotswap_lab — resident model variants in one running SGLang engine

Research prototype (development only, trusted code). Builds on the forward hot reload
plugin of #53817: instead of recapturing every decode graph on each swap, each candidate
("variant") gets its own decode graphs for a chosen set of batch sizes, captured once
next to the base graphs. Switching variants is then a pointer swap plus a KV flush
(~1.5 ms), so agents can run interleaved A/B measurements on a warm engine.

```bash
pip install --no-deps -e examples/plugins/hotswap_lab
export SGLANG_HOTSWAP_LAB=1
```

```python
from sglang_hotswap_lab import load_variant, activate, unload_variant, status
engine = sgl.Engine(model_path=..., disable_prefill_cuda_graph=True)
load_variant(engine, "rms_triton", "cand.py", capture_bs=[1, 8, 32])  # 1-5 s
activate(engine, "rms_triton")  # ms
activate(engine, "base")
unload_variant(engine, "rms_triton")
```

Candidate module (all optional): `make_forward(original)`, `apply(model)` / `revert(model)`
for process-wide patches that must be live only while the variant is active.

Admin HTTP server with an experiment queue:
`python -m sglang_hotswap_lab.server --port 31000 --model-path ... --disable-prefill-cuda-graph`.

Design, measurements and limitations: [HOTSWAP_STUDY.md](HOTSWAP_STUDY.md).
