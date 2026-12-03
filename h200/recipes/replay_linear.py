"""Reuse the native BF16 matmul result below PyTorch's autograd dispatch."""
import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from ascend910b.ops import accelerated, step_optimized

from .weight_cache import (active_weight_cache, capture_checkpoint_output, captures_checkpoint_output,
                           take_checkpoint_output)


class _ReplayMatmul(TorchDispatchMode):
    def __init__(self, role, cached):
        super().__init__()
        self.role, self.cached = role, cached

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func not in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default):
            return func(*args, **(kwargs or {}))
        if self.cached is not None:
            return self.cached
        result = func(*args, **(kwargs or {}))
        capture_checkpoint_output(self.role, result)
        return result


class _CachedCast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, value):
        ctx.original_dtype = weight.dtype
        return value.detach()

    @staticmethod
    def backward(ctx, grad):
        return grad.to(ctx.original_dtype), None


def bf16_linear(x, weight, bias, role):
    if (step_optimized(weight) and weight.dtype == torch.float32
            and torch.is_autocast_enabled(x.device.type) and torch.get_autocast_dtype(x.device.type) == torch.bfloat16):
        cache = active_weight_cache()
        if cache is not None:
            entry = cache.get(weight, "bf16_weight")
            if entry is None and cache.fits(weight, 2 * weight.numel()):
                entry = (weight.detach().bfloat16(),)
                cache.put(weight, "bf16_weight", entry)
            if entry is not None:
                weight = _CachedCast.apply(weight, entry[0])
    if (x.is_cuda or accelerated(x)) and x.is_contiguous():
        cached = take_checkpoint_output(role)
        if cached is not None or captures_checkpoint_output(role):
            with _ReplayMatmul(role, cached):
                if step_optimized(x) and bias is None:
                    value = torch.mm(x.reshape(-1, x.size(-1)), weight.T)
                    return value.reshape(*x.shape[:-1], weight.size(0))
                return F.linear(x, weight, bias)
    return F.linear(x, weight, bias)
