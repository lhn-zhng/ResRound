"""Paired RHT128 / MS-EDEN for the two operands of each gradient GEMM.

Use one launch per stage, even when the operands have different heights.
No sharing of maxima or random draws across operands.
"""
import torch
import triton
import triton.language as tl

from triton.language.extra.cuda import libdevice

from .eden_cuda import _decode_tile, _estimate_values, _noise
from .rotation_cuda import _transform
from .cuda_quantize import _maximum
from ..native_reference.joint_fit import _codes, _level


@triton.jit
def _row16(X, Peak, Out, Global, GROUPS: tl.constexpr, METIS: tl.constexpr = False,
           SR: tl.constexpr = False):
    # BF16 input, full tiles, no metadata. Compute the correctly rounded
    # global scale here to avoid three scalar kernels per projection input.
    pid = tl.program_id(0)
    idx = pid * (16 * GROUPS) + tl.arange(0, 16 * GROUPS)
    x = tl.load(X + idx).to(tl.float32).reshape(GROUPS, 16)
    if METIS:
        # Match PyTorch CUDA scalar division by 6 and tensor division by scale.
        # Peak supplies the FP32 decoding step. Global supplies PyTorch noise.
        step = tl.load(Peak)
        a = tl.abs(x)
        raw = tl.reduce(a, 1, _maximum) * 0.1666666716337204 + 1.e-9
        z = tl.div_rn(a, (raw * .5)[:, None])
        z = z - (tl.maximum(z - 4., 0.) * .5 + tl.maximum(z - 8., 0.) * .25)
        if SR:
            z = z + (tl.load(Global + idx).reshape(GROUPS, 16) - .5)
        z = libdevice.rint(z)
        level = (z + (tl.maximum(z - 4., 0.) + tl.maximum(z - 6., 0.) * 2.)) * .5
        decoded = tl.div_rn(raw, step).to(tl.float8e4nv).to(tl.float32) * step
        value = tl.where(x < 0., -level, level) * decoded[:, None]
    else:
        scale = tl.div_rn(tl.load(Peak), 2688.)
        if pid == 0:
            tl.store(Global, scale)
        a = tl.abs(x)
        peak = tl.reduce(a, 1, _maximum)
        micro = tl.minimum(tl.div_rn(peak, 6. * _maximum(scale, 1.e-35)), 448.,
                           propagate_nan=tl.PropagateNan.ALL).to(tl.float8e4nv)
        step = micro.to(tl.float32) * scale
        code = _codes(a * tl.div_rn(1., _maximum(step, 1.e-35))[:, None])
        level = _level(code)
        value = tl.where(x < 0., -level, level) * step[:, None]
    tl.store(Out + idx, value.reshape(16 * GROUPS))


def metis_row16(x, peak, sr):
    # U.T is column-major. Draw in the original block layout so that SR uses
    # exactly the reference noise for each element and consumes the same RNG.
    step = (peak / 6 + 1.e-9) / 448
    rows = x.contiguous()
    noise = (torch.rand_like(x.view(len(x), -1, 16), dtype=torch.float32).contiguous()
             if sr else rows)
    out = torch.empty_like(rows, dtype=torch.float32)
    with torch.cuda.device(x.device):
        _row16[(x.numel() // 2048,)](rows, step, out, noise, 128, True, sr, enable_fp_fusion=False)
    return out if x.is_contiguous() else torch.empty_like(x, dtype=out.dtype).copy_(out)


def row16(x, amax):
    out, scale = torch.empty_like(x), torch.empty_like(amax)
    with torch.cuda.device(x.device):
        _row16[(x.numel()//2048,)](x, amax, out, scale, 128, enable_fp_fusion=False)
    return out, scale


def supported(a, b):
    return (a.size(1) == b.size(1) and a.size(1) % 128 == 0
            and all(x.dtype == torch.bfloat16 and x.ndim == 2 and x.is_cuda
                    and x.size(0) % 32 == 0 and 0 < x.numel() <= 2**31 - 1
                    and (x.is_contiguous() or x.T.is_contiguous()) for x in (a, b))
            and a.numel() + b.numel() < 2**31)


@triton.jit
def _encode(A, B, Basis, Payload, Scales, Peaks, M: tl.constexpr, N: tl.constexpr,
            K: tl.constexpr, TA: tl.constexpr, TB: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (K//128) * 32 + tl.arange(0, 32)
    col = pid % (K//128) * 128 + tl.arange(0, 128)
    if pid < M//32 * (K//128):
        rot = _transform(A, Basis, M, K, row, col, 32, 128, TA)
    else:
        rot = _transform(B, Basis, N, K, row - M, col, 32, 128, TB)
    # E2M1 values are exact signed multiples of 1/2. Store the already
    # decoded levels in one byte; the second pass then needs no lookup.
    code, scale = _estimate_values(rot.reshape(256, 16), 256, True)
    group_col = pid % (K//128) * 8 + tl.arange(0, 8)
    tl.store(Scales + row[:, None] * (K//16) + group_col[None, :], scale.reshape(32, 8))
    tl.store(Payload + row[:, None] * K + col[None, :], code.reshape(32, 128))
    tl.store(Peaks + pid, tl.max(scale.to(tl.float32), 0))


@triton.jit(do_not_specialize=["sa", "sb"])
def _noises(Noise, sa, sb, G: tl.constexpr):
    if tl.program_id(1) == 0:
        _noise(Noise, sa, G, 128)
    else:
        _noise(Noise + 2*G, sb, G, 128)


@triton.jit
def _decode_pair(Payload, Scales, MaxA, MaxB, Noise, Out, GA: tl.constexpr, GB: tl.constexpr,
                 G: tl.constexpr):
    pid = tl.program_id(0)
    if pid < GA//64:
        _decode_tile(Payload, Scales, MaxA, Noise, Out, GA, G, pid, 64, True)
    else:
        _decode_tile(Payload + GA*16, Scales + GA, MaxB, Noise + 2*G,
                     Out + GA*16, GB, G, pid - GA//64, 64, True)


def pair(a, b, matrix, sa, sb):
    m, k = a.shape
    n = b.size(0)
    g = k // 16
    payload = a.new_empty((m+n, k), dtype=torch.int8)
    scales = a.new_empty((m+n)*g)
    peaks = a.new_empty((m+n)*k//4096, dtype=torch.float32)
    noise = a.new_empty(4*g, dtype=torch.int32)
    out = a.new_empty((m+n, k))
    with torch.cuda.device(a.device):
        _encode[(peaks.numel(),)](a, b, matrix, payload, scales, peaks, m, n, k,
                                  not a.is_contiguous(), not b.is_contiguous(), enable_fp_fusion=False)
        pivot = m*k//4096
        ma, mb = peaks[:pivot].amax(), peaks[pivot:].amax()
        _noises[(triton.cdiv(g, 128), 2)](noise, sa, sb, g)
        _decode_pair[((m+n)*g//64,)](payload, scales, ma, mb, noise, out, m*g, n*g, g,
                                      enable_fp_fusion=False)
    return out[:m], out[m:]
