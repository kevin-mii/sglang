"""Variant: ~fixed extra GPU work per forward; must show up only while active."""
import functools

import torch

_W = {}


def make_forward(original):
    _W["a"] = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)

    @functools.wraps(original)
    def forward(*args, **kwargs):
        a = _W["a"]
        for _ in range(20):
            a @ a
        return original(*args, **kwargs)

    return forward
