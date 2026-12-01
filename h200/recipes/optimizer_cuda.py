"""Memory-bandwidth-limited FP32 AdamW update for PyTorch 2.8's scalar path."""
import torch
import triton
import triton.language as tl

from .activation_cuda import _add_exact, _div_exact, _mul_exact


@triton.jit
def _adamw_kernel(Param, Grad, Mean, Variance, N, Decay, Correction, Rate, Eps,
                  WEIGHT_DECAY: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    param = tl.load(Param + i, mask, 0.)
    grad = tl.load(Grad + i, mask, 0.)
    mean = tl.load(Mean + i, mask, 0.)
    variance = tl.load(Variance + i, mask, 0.)

    if WEIGHT_DECAY:
        param = _mul_exact(param, Decay)
    # The fused multiply-adds correspond to CUDA lerp, addcmul and addcdiv.
    mean = tl.fma(.1, _add_exact(grad, -mean), mean)
    variance = tl.fma(.05, _mul_exact(grad, grad), _mul_exact(variance, .95))
    denom = _add_exact(_mul_exact(tl.sqrt_rn(variance), Correction), Eps)
    param = tl.fma(Rate, _div_exact(mean, denom), param)

    tl.store(Param + i, param, mask)
    tl.store(Mean + i, mean, mask)
    tl.store(Variance + i, variance, mask)


def update(param, grad, mean, variance, decay, correction, rate, eps, weight_decay):
    if param.numel() == 0:
        return
    with torch.cuda.device(param.device):
        _adamw_kernel[(triton.cdiv(param.numel(), 1024),)](
            param, grad, mean, variance, param.numel(), decay, correction, rate, eps, weight_decay, 1024,
            enable_fp_fusion=False)
    torch.autograd.graph.increment_version((param, mean, variance))
