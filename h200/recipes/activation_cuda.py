"""Fused BF16 activation operators with PyTorch's intermediate BF16 rounding."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


# Preserve FP32 subnormals on both architectures. The default Triton
# lowering can select instructions with flush-to-zero behavior.
@triton.jit
def _mul_exact(x, y):
    return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [x, y],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _div_exact(x, y):
    return tl.inline_asm_elementwise("div.rn.f32 $0, $1, $2;", "=f,f,f", [x, y],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _silu(x, exp):
    return _div_exact(x, 1. + exp)


@triton.jit
def _swiglu_kernel(X, G, Y, N, WIDTH: tl.constexpr, BACKWARD: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    offset = (i // WIDTH).to(tl.int64) * (2 * WIDTH) + i % WIDTH
    gate = tl.load(X + offset, i < N, 0.).to(tl.float32)
    val = tl.load(X + offset + WIDTH, i < N, 0.).to(tl.float32)
    exp = libdevice.exp(-gate)
    silu = _silu(gate, exp).to(tl.bfloat16).to(tl.float32)
    if BACKWARD:
        g = tl.load(G + i, i < N, 0.).to(tl.float32)
        d_silu = _mul_exact(g, val).to(tl.bfloat16).to(tl.float32)
        sigmoid = _div_exact(tl.full((), 1., tl.float32), 1. + exp)
        factor = tl.fma(gate, 1. - sigmoid, 1.)
        tl.store(Y + offset, _mul_exact(_mul_exact(d_silu, sigmoid), factor), i < N)
        tl.store(Y + offset + WIDTH, _mul_exact(g, silu), i < N)
    else:
        tl.store(Y + i, _mul_exact(silu, val), i < N)


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        width = x.size(-1) // 2
        y = torch.empty((*x.shape[:-1], width), dtype=x.dtype, device=x.device)
        with torch.cuda.device(x.device):
            _swiglu_kernel[(triton.cdiv(y.numel(), 1024),)](
                x, y, y, y.numel(), width, False, 1024, enable_fp_fusion=False)
        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        grad = grad.contiguous()
        result = torch.empty_like(x)
        with torch.cuda.device(x.device):
            _swiglu_kernel[(triton.cdiv(grad.numel(), 1024),)](
                x, grad, result, grad.numel(), x.size(-1) // 2, True, 1024, enable_fp_fusion=False)
        return result


def swiglu(x):
    return _SwiGLU.apply(x)


@triton.jit
def _rotary_lane(X, Cos, Sin, Y, idx, mask,
                 S: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                 SB: tl.constexpr, SS: tl.constexpr, SH: tl.constexpr, SD: tl.constexpr,
                 BACKWARD: tl.constexpr):
    d = idx % D
    h = idx // D % H
    s = idx // (H * D) % S
    batch = idx // (S * H * D)
    mate = d ^ (D // 2)
    base = batch.to(tl.int64) * SB + s * SS + h * SH
    a = tl.load(X + base + d * SD, mask, 0.).to(tl.float32)
    b = tl.load(X + base + mate * SD, mask, 0.).to(tl.float32)
    cos = tl.load(Cos + s * D + d, mask, 0.).to(tl.float32)
    if BACKWARD:
        sin = tl.load(Sin + s * D + mate, mask, 0.).to(tl.float32)
        rotated = tl.where(d < D // 2, b, -b) * sin
    else:
        sin = tl.load(Sin + s * D + d, mask, 0.).to(tl.float32)
        rotated = tl.where(d < D // 2, -b, b) * sin
    direct = (a * cos).to(tl.bfloat16).to(tl.float32)
    rotated = rotated.to(tl.bfloat16).to(tl.float32)
    tl.store(Y + idx, direct + rotated, mask)


@triton.jit
def _rotary_kernel(Q, K, Cos, Sin, Yq, Yk, N, S: tl.constexpr,
                   H: tl.constexpr, D: tl.constexpr,
                   QB: tl.constexpr, QS: tl.constexpr, QH: tl.constexpr, QD: tl.constexpr,
                   KB: tl.constexpr, KS: tl.constexpr, KH: tl.constexpr, KD: tl.constexpr,
                   BACKWARD: tl.constexpr, B: tl.constexpr):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    if tl.program_id(1) == 0:
        _rotary_lane(Q, Cos, Sin, Yq, idx, idx < N, S, H, D, QB, QS, QH, QD, BACKWARD)
    else:
        _rotary_lane(K, Cos, Sin, Yk, idx, idx < N, S, H, D, KB, KS, KH, KD, BACKWARD)


def _rotate(q, k, cos, sin, backward):
    out_q = torch.empty_like(q, memory_format=torch.contiguous_format)
    out_k = torch.empty_like(k, memory_format=torch.contiguous_format)
    with torch.cuda.device(q.device):
        _rotary_kernel[(triton.cdiv(q.numel(), 1024), 2)](
            q, k, cos, sin, out_q, out_k, q.numel(), *q.shape[1:], *q.stride(), *k.stride(),
            backward, 1024, enable_fp_fusion=False)
    return out_q, out_k


class _Rotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin):
        ctx.save_for_backward(cos, sin)
        return _rotate(q, k, cos, sin, False)

    @staticmethod
    def backward(ctx, grad_q, grad_k):
        cos, sin = ctx.saved_tensors
        q, k = _rotate(grad_q, grad_k, cos, sin, True)
        return q, k, None, None


def rotary_qk(q, k, cos, sin):
    return _Rotary.apply(q, k, cos, sin)
