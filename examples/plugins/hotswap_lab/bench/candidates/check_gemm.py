"""Adapted from the PR #53817 comment: serve the same outputs, but check every eager
GEMM call: fp32 reference (wrong kernel?), row 0 alone (batch-variant?), same call
again (nondeterministic?)."""
import collections, functools, json, os
import torch

OUT = os.environ.get("HOTSWAP_GEMM_REPORT", "gemm_check.json")
STATS = collections.defaultdict(lambda: {"calls": 0, "max_relerr": 0.0, "M_seen": set(), "batch_variant_M": set(), "nondet_M": set()})
_undo = []


class _Check:
    def __init__(self, orig, name):
        self.orig, self.name = orig, name

    def apply(self, layer, x, bias=None):
        y = self.orig.apply(layer, x, bias)
        if torch.cuda.is_current_stream_capturing():
            return y
        s, M = STATS[self.name], x.shape[0]
        ref = x.float() @ layer.weight.float().t()
        s["calls"] += 1
        s["M_seen"].add(M)
        s["max_relerr"] = max(s["max_relerr"], float((y.float() - ref).norm() / ref.norm()))
        if not torch.equal(y[:1], self.orig.apply(layer, x[:1].clone(), bias)):
            s["batch_variant_M"].add(M)
        if not torch.equal(y, self.orig.apply(layer, x.clone(), bias)):
            s["nondet_M"].add(M)
        return y

    def __getattr__(self, name):
        return getattr(self.orig, name)


def make_forward(original_forward):
    model = original_forward.__self__
    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("qkv_proj", "o_proj", "gate_up_proj", "down_proj"):
            _undo.append((mod, mod.quant_method))
            mod.quant_method = _Check(mod.quant_method, leaf)
    return functools.wraps(original_forward)(lambda *a, **k: original_forward(*a, **k))


def teardown():
    report = {n: {k: sorted(v) if isinstance(v, set) else v for k, v in s.items()} for n, s in STATS.items()}
    json.dump(report, open(OUT, "w"), indent=1)
    for mod, qm in _undo:
        mod.quant_method = qm
    _undo.clear()
