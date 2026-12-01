"""Fused CUDA updates with the state and arithmetic of the offline AdamW."""
import struct

import torch

from .recipes.acceleration import enabled


def adamw_class(weight):
    if torch.__version__.split(".")[:2] == ["2", "8"] and enabled(weight):
        return AdamW
    return torch.optim.AdamW


def _supported(group):
    return (group["betas"] == (.9, .95) and group["decoupled_weight_decay"] and group["foreach"] is False
            and all(type(group[key]) in (float, int) for key in ("lr", "weight_decay", "eps"))
            and not any(group[key] for key in ("amsgrad", "maximize", "capturable", "differentiable", "fused"))
            and all(p.is_cuda and p.dtype == torch.float32 and p.is_contiguous() and p.grad.is_contiguous()
                    for p in group["params"] if p.grad is not None))


class AdamW(torch.optim.AdamW):
    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None or not all(_supported(group) for group in self.param_groups):
            return super().step(closure)
        self._cuda_graph_capture_health_check()
        from .recipes.optimizer_cuda import update

        for group in self.param_groups:
            params, grads, first, second, steps = [], [], [], [], []
            self._init_group(group, params, grads, first, second, [], steps)
            lr, decay, eps = group["lr"], group["weight_decay"], group["eps"]
            corrections = {}
            for param, grad, mean, variance, counter in zip(params, grads, first, second, steps, strict=True):
                counter.add_(1)
                step = counter.item()
                if step not in corrections:
                    bias2_sqrt = (1. - .95**step)**.5
                    # PyTorch casts the denominator to FP32 before taking its
                    # reciprocal for CUDA tensor/scalar division.
                    denominator = struct.unpack("f", struct.pack("f", bias2_sqrt))[0]
                    corrections[step] = 1. / denominator, -lr / (1. - .9**step)
                correction, step_size = corrections[step]
                update(param, grad, mean, variance, 1. - lr * decay, correction, step_size, eps, bool(decay))
