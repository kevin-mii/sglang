"""Variant: RMSNorm (incl. fused residual add) through a freshly written Triton kernel.
Exercises the 'new JIT kernel' path: first load pays Triton compile, later loads hit
the on-disk cache. BLOCK is a knob an agent would tune; change it to force a recompile."""
import torch
import triton
import triton.language as tl

from sglang.srt.layers.layernorm import RMSNorm

BLOCK = 4096


@triton.jit
def _rms_kernel(x_ptr, r_ptr, w_ptr, out_ptr, rout_ptr, N, eps,
                HAS_RES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_RES:
        r = tl.load(r_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        x = x + r
        tl.store(rout_ptr + row * N + cols, x.to(rout_ptr.dtype.element_ty), mask=mask)
    var = tl.sum(x * x, axis=0) / N
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = x * tl.rsqrt(var + eps) * w
    tl.store(out_ptr + row * N + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


def _forward(self, x, residual=None, *args, **kwargs):
    shape = x.shape
    x2 = x.reshape(-1, shape[-1]).contiguous()
    n = x2.shape[-1]
    out = torch.empty_like(x2)
    if residual is not None:
        r2 = residual.reshape(-1, n).contiguous()
        rout = torch.empty_like(r2)
        _rms_kernel[(x2.shape[0],)](x2, r2, self.weight, out, rout, n,
                                     self.variance_epsilon, HAS_RES=True, BLOCK=BLOCK)
        return out.view(shape), rout.view(shape)
    _rms_kernel[(x2.shape[0],)](x2, x2, self.weight, out, out, n,
                                 self.variance_epsilon, HAS_RES=False, BLOCK=BLOCK)
    return out.view(shape)


_saved = {}


def apply(model):
    for mod in model.modules():
        if isinstance(mod, RMSNorm) and not kwargs_unsupported(mod):
            _saved[mod] = mod._forward_method
            mod._forward_method = _forward.__get__(mod)


def kwargs_unsupported(mod):
    return mod.variance_size_override is not None or mod.cast_x_before_out_mul


def revert(model):
    for mod, prev in _saved.items():
        mod._forward_method = prev
    _saved.clear()
