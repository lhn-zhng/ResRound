"""Qwen Quartet II 4/6 forward QDQ for Hopper.

Numerical port of IST-DASLab Quartet-II, kernels/csrc/round_four_six.cu
(Copyright 2025-2026 IST Austria, developed by Erik Schultheis, Apache-2.0).
Uses ordinary BF16 stores, without the Blackwell-specific packed MMA layout.
"""
import torch
import triton
import triton.language as tl

from ..native_reference.joint_fit import _codes, _level


@triton.jit
def _rcp(v):
    return tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", constraints="=f,f",
                                     args=[v], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _candidate(x, peak, global_scale, inv, G: tl.constexpr):
    scale = tl.minimum(448., (peak * inv) * _rcp(global_scale)).to(tl.float8e4nv).to(tl.float32)
    factor = _rcp(tl.where(scale == 0., 1., scale) * global_scale)
    code = _codes(x * factor[:, None])
    unit = scale * global_scale
    error = tl.fma(-_level(code), unit[:, None], x)
    # Each native lane accumulates four pairs with FMA, then sums the two
    # components and exchanges a subtotal with its neighbour.
    ev, od = tl.split(tl.reshape(error, (G, 2, 4, 2)))
    a, c = tl.split(tl.reshape(ev, (G, 2, 2, 2)))
    b, d = tl.split(tl.reshape(od, (G, 2, 2, 2)))
    e0, e2 = tl.split(a)
    e1, e3 = tl.split(c)
    o0, o2 = tl.split(b)
    o1, o3 = tl.split(d)
    left = tl.fma(e3, e3, tl.fma(e2, e2, tl.fma(e1, e1, e0 * e0)))
    right = tl.fma(o3, o3, tl.fma(o2, o2, tl.fma(o1, o1, o0 * o0)))
    lo, hi = tl.split(left + right)
    return code, unit, lo + hi


@triton.jit
def _forward(X, MAXIMUM, Y, C, S, COUNT, META: tl.constexpr, G: tl.constexpr):
    group = tl.program_id(0) * G + tl.arange(0, G)
    pos = group[:, None] * 16 + tl.arange(0, 16)[None, :]
    raw = tl.load(X + pos, mask=pos < COUNT, other=0.).to(tl.float32)
    x = tl.abs(raw)
    peak = tl.max(x, 1)
    m = tl.load(MAXIMUM)
    scale = tl.where(m == 0., 1., (m * (1. / 256.)) * (1. / 6.))
    a, sa, ea = _candidate(x, peak, scale, 1. / 6., G)
    b, sb, eb = _candidate(x, peak, scale, .25, G)
    code = tl.where((eb < ea)[:, None], b, a)
    unit = tl.where(eb < ea, sb, sa)
    value = _level(code) * unit[:, None]
    tl.store(Y + pos, tl.where(raw < 0., -value, value), mask=pos < COUNT)
    if META:
        tl.store(C + pos, tl.where(raw < 0., -code, code), mask=pos < COUNT)
        tl.store(S + group, unit, mask=group * 16 < COUNT)


def encode(x, amax, metadata=False):
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or x.shape[-1] % 16 or x.numel() >= 2**31:
        raise ValueError("Expected contiguous BF16 row-16 Qwen projection")
    y = torch.empty_like(x)
    codes = torch.empty_like(x, dtype=torch.int8) if metadata else None
    scales = x.new_empty((len(x), x.shape[1]//16), dtype=torch.float32) if metadata else None
    _forward[(triton.cdiv(x.numel(), 1024),)](x, amax, y, codes, scales, x.numel(), metadata, 64,
                                              enable_fp_fusion=False)
    return y, codes, scales
