"""Identity candidate: measures the pure swap + decode-graph recapture cost."""
import functools


def make_forward(original):
    return functools.wraps(original)(lambda *a, **k: original(*a, **k))
