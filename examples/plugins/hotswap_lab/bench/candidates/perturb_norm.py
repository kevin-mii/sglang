"""Op-level kernel swap: pin every RMSNorm instance to its pure-torch forward_native
(instead of the aiter/JIT kernel). Numerics change slightly; restore must give back
the exact baseline. Uses BaseFusedOp's per-instance `_forward_method` pin."""
import functools

from sglang.srt.layers.layernorm import RMSNorm

_undo = []


def make_forward(original):
    model = original.__self__
    for _, mod in model.named_modules():
        if isinstance(mod, RMSNorm):
            _undo.append((mod, mod._forward_method))
            mod._forward_method = mod.forward_native
    return functools.wraps(original)(lambda *a, **k: original(*a, **k))


def teardown():
    for mod, prev in _undo:
        mod._forward_method = prev
    _undo.clear()
