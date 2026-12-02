"""Reuse the native BF16 matmul result below PyTorch's autograd dispatch."""
import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from ascend910b.ops import accelerated

from .weight_cache import (capture_checkpoint_output, captures_checkpoint_output,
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


def bf16_linear(x, weight, bias, role):
    if (x.is_cuda or accelerated(x)) and x.is_contiguous():
        cached = take_checkpoint_output(role)
        if cached is not None or captures_checkpoint_output(role):
            with _ReplayMatmul(role, cached):
                return F.linear(x, weight, bias)
    return F.linear(x, weight, bias)
