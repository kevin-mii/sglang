"""Cold vs cached Triton compile of the candidate RMSNorm kernel (fresh TRITON_CACHE_DIR)."""
import os, sys, tempfile, time, importlib.util
cache = tempfile.mkdtemp(prefix="tcache-")
os.environ["TRITON_CACHE_DIR"] = cache
import torch
spec = importlib.util.spec_from_file_location("c", str(__import__("pathlib").Path(__file__).resolve().parent / "candidates" / "v_triton_rmsnorm.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
x = torch.randn(8, 2048, device="cuda", dtype=torch.bfloat16); w = torch.ones(2048, device="cuda", dtype=torch.bfloat16)
out = torch.empty_like(x)
def run(nw):
    torch.cuda.synchronize(); t = time.perf_counter()
    m._rms_kernel[(8,)](x, x, w, out, out, 2048, 1e-6, HAS_RES=False, BLOCK=4096, num_warps=nw)
    torch.cuda.synchronize(); return time.perf_counter() - t
print({"cold_compile_s": round(run(4), 3), "in_process_cached_s": round(run(4), 5), "cold_other_config_s": round(run(8), 3)})
