"""Variant: every RMSNorm runs its pure-torch forward_native (op-level kernel swap)."""
from sglang.srt.layers.layernorm import RMSNorm

_saved = {}


def apply(model):
    for mod in model.modules():
        if isinstance(mod, RMSNorm):
            _saved[mod] = mod._forward_method
            mod._forward_method = mod.forward_native


def revert(model):
    for mod, prev in _saved.items():
        mod._forward_method = prev
    _saved.clear()
