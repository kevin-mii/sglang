"""Adds ~a fixed amount of valid GPU work to every forward (captured into the graph),
so a swap is visible in decode latency and must disappear after restore."""
import functools

import torch

_W = {}


def make_forward(original):
    dev = torch.device("cuda", torch.cuda.current_device())
    _W["a"] = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)

    @functools.wraps(original)
    def forward(*args, **kwargs):
        a = _W["a"]
        for _ in range(20):
            a @ a  # result dropped: pure extra work
        return original(*args, **kwargs)

    return forward
