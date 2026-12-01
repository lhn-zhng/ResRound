"""AAAI comparison methods in the Hopper BF16-GEMM numerical backend."""
from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.nn import functional as F

from .acceleration import enabled
from .core import linear, quantize, split_sar, te_backward
from .tetrajet import TetraLinear, after_tetra_steps, baseline_recompute


@contextmanager
def _full_precision(device):
    # The paper's full-row guard is an FP32 reduction and disallows TF32.
    allow_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else None
    with torch.autocast(device.type, enabled=False):
        try:
            if allow_tf32:
                torch.backends.cuda.matmul.allow_tf32 = False
            yield
        finally:
            if allow_tf32:
                torch.backends.cuda.matmul.allow_tf32 = True


def _round_weight(weight, activation, activation_payload=None):
    """Fixed-scale AWR, matching the strided sample, two proposals and full-row guard."""
    nearest = quantize(weight, tile=16)
    if weight.shape[1] % 128:
        raise ValueError("AWR input width must be a multiple of 128")
    with _full_precision(weight.device):
        stride = math.ceil(activation.size(0) / 1024)
        sample = slice(0, min(activation.size(0), 1024 * stride), stride)
        accelerate = (weight.dtype == torch.bfloat16 and weight.is_contiguous()
                      and nearest.codes.is_contiguous() and nearest.scale.is_contiguous()
                      and not (torch.is_grad_enabled() and (weight.requires_grad or activation.requires_grad
                               or (activation_payload is not None and activation_payload.scale.requires_grad)))
                      and enabled(weight))
        if accelerate:
            from .awr_cuda import decode_sample, refine_weight
        if activation_payload is None:
            x = activation[sample].float()
        elif (accelerate and activation_payload.codes.stride(1) == 1
              and activation_payload.scale.stride(1) == 1):
            with torch.cuda.device(weight.device):
                x = decode_sample(activation_payload.codes[sample], activation_payload.scale[sample])
        else:
            code = activation_payload.codes[sample]
            levels = activation.new_tensor((0., .5, 1., 1.5, 2., 3., 4., 6.), dtype=torch.float32)
            scale = activation_payload.scale[sample].expand(-1, -1, 16).flatten(1)
            x = levels[code.abs().long()] * code.sign() * scale[:, :weight.size(1)]
        blocks = x.size(1) // 128
        xg = x.reshape(-1, blocks, 128)
        gram = torch.einsum("sbi,sbj->bij", xg, xg)
        gram = (gram + torch.diag_embed(gram.diagonal(dim1=-2, dim2=-1))) * .5
        diagonal = gram.diagonal(dim1=-2, dim2=-1)
        if accelerate:
            with torch.cuda.device(weight.device):
                return refine_weight(weight, nearest, x, gram, diagonal)
        levels = weight.new_tensor((0., .5, 1., 1.5, 2., 3., 4., 6.), dtype=torch.float32)
        rounded = torch.empty_like(weight)
        for start in range(0, weight.size(0), 128):
            rows = slice(start, start + 128)
            w = weight[rows].float()
            scale = nearest.scale[rows].expand(-1, -1, 16).reshape_as(w)
            code = nearest.codes[rows].abs().long()
            q = levels[code].copysign(w) * scale
            normalized = w.abs() / scale.clamp_min(1.e-35)
            upper = torch.bucketize(normalized.contiguous(), levels).clamp_max(7)
            lower = torch.bucketize(normalized.contiguous(), levels, right=True).sub(1).clamp_min(0)
            other = torch.where(code == lower, upper, lower)
            delta = ((levels[other].copysign(w) * scale) - q).reshape(-1, blocks, 128)
            error = (q - w).reshape_as(delta)
            changes = torch.zeros_like(delta)
            active = delta != 0
            for _ in range(2):
                residual = torch.einsum("bij,rbj->rbi", gram, error + changes)
                cost = 2 * delta * residual + delta.square() * diagonal
                best, index = cost.masked_fill(~active, torch.inf).min(-1, keepdim=True)
                proposed = torch.where(best < 0, delta.gather(-1, index), 0.)
                changes.scatter_add_(-1, index, proposed)
                active.scatter_(-1, index, False)
            old = x @ error.flatten(1).T
            new = old + x @ changes.flatten(1).T
            old_energy = old.square().sum(0)
            new_energy = new.square().sum(0)
            margin = 64 * torch.finfo(torch.float32).eps * torch.maximum(old_energy, new_energy).clamp_min(1.)
            accept = new_energy < old_energy - margin
            rounded[rows] = torch.where(accept[:, None], q + changes.flatten(1), q)
    return rounded


class _AwrFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, module):
        # The source builds this payload from the first microbatch of each weight generation.
        flat = x.reshape(-1, x.shape[-1]).bfloat16()
        w = weight.bfloat16()
        dense, protected = split_sar(flat) if module.recipe == "sar_awr" else (flat, None)
        refresh = module.cache is None or module.version != weight._version
        payload = quantize(dense, metadata=refresh)
        dense_q = payload.value
        if refresh:
            module.cache = _round_weight(w, dense_q, payload)
            module.version = weight._version
        out = dense_q @ module.cache.T
        if protected is not None:
            out = torch.addmm(out, protected, w.T)
        ctx.save_for_backward(flat, w)
        ctx.shape, ctx.xdtype, ctx.wdtype = x.shape, x.dtype, weight.dtype
        return out.reshape(*x.shape[:-1], weight.size(0))

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        dx, dw = te_backward(grad, x, w)
        return dx.reshape(ctx.shape).to(ctx.xdtype), dw.to(ctx.wdtype), None


class ComparisonLinear(nn.Linear):
    def __init__(self, inputs, outputs, bias, recipe, role):
        super().__init__(inputs, outputs, bias=bias)
        self.recipe, self.role = recipe, role
        self.cache, self.version = None, -1

    def forward(self, x):
        if self.recipe == "quartet_ii":
            return linear(x, self.weight, self.bias, self.recipe, self.role)
        if self.role == "fc2":
            recipe = "sar" if self.recipe == "sar_awr" else "nvfp4"
            return linear(x, self.weight, self.bias, recipe, self.role)
        out = _AwrFunction.apply(x, self.weight, self)
        return out if self.bias is None else out + self.bias.to(out.dtype)


def make_linear(in_features, out_features, bias, recipe, role):
    if recipe == "tetrajet_v2":
        return TetraLinear(in_features, out_features, bias, role=role)
    if recipe in ("quartet_ii", "awr", "sar_awr"):
        return ComparisonLinear(in_features, out_features, bias, recipe, role)
    raise ValueError(f"Unknown comparison recipe {recipe!r}")


def after_optimizer_step(model, optimizer, step):
    tetra_layers = []
    for module in model.modules():
        if isinstance(module, TetraLinear):
            tetra_layers.append(module)
        elif isinstance(module, ComparisonLinear):
            module.cache = None
    if tetra_layers:
        after_tetra_steps(tetra_layers, step)
