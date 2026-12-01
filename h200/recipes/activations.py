"""Select the fused Llama activation operators on supported CUDA inputs."""
import torch
from torch import nn
from torch.nn import functional as F

from .acceleration import enabled


class RMSNorm(nn.RMSNorm):
    def forward(self, x):
        if (x.ndim == 3 and x.dtype == torch.bfloat16 and x.is_contiguous()
                and 0 < x.numel() <= 2**31 - 1 and self.normalized_shape == (x.size(-1),)
                and x.size(-1) in (128, 2048, 4096) and self.eps is not None
                and self.weight is not None and self.weight.dtype == torch.float32
                and self.weight.device == x.device and self.weight.is_contiguous() and enabled(x)):
            from .activation_cuda import rms_norm
            return rms_norm(x, self.weight, self.eps)
        return super().forward(x)


def swiglu(x):
    if (x.dtype == torch.bfloat16 and x.is_contiguous() and x.size(-1) % 2 == 0
            and 0 < x.numel() <= 2**31 - 1 and enabled(x)):
        from .activation_cuda import swiglu as fused
        return fused(x)
    gate, value = x.chunk(2, dim=-1)
    return F.silu(gate) * value


def rotary_qk(q, k, cos, sin):
    if (q.dtype == torch.bfloat16 and k.dtype == q.dtype and cos.dtype == q.dtype and sin.dtype == q.dtype
            and q.device == k.device == cos.device == sin.device
            and q.ndim == 4 and q.shape == k.shape and q.shape[-1] in (32, 64, 128)
            and cos.shape == sin.shape == (q.shape[1], 1, q.shape[-1])
            and cos.is_contiguous() and sin.is_contiguous() and 0 < q.numel() <= 2**31 - 1
            and not (cos.requires_grad or sin.requires_grad) and enabled(q)):
        from .activation_cuda import rotary_qk as fused
        return fused(q, k, cos, sin)

    def rotate(x):
        lo, hi = x.chunk(2, dim=-1)
        return x * cos + torch.cat((-hi, lo), -1) * sin

    return rotate(q), rotate(k)
