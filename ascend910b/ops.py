"""910B primitives. E4M3 values are represented by their integer code on this device."""
from functools import lru_cache
import os

import torch


def accelerated(x):
    return x.device.type == "npu" and os.environ.get("ASCEND_ACCEL", "1") == "1"


def e4m3_code(magnitude):
    # Round FP32 to nearest-even, saturating at E4M3FN's last finite code.
    x = magnitude.float().clamp(0, 448).contiguous()
    bits = x.view(torch.int32)
    normal = ((bits + 0x7ffff + ((bits >> 20) & 1)) >> 20) - 960
    return torch.where(x < 2.0**-6, (x * 512).round().int(), normal)


def e4m3_value(code):
    code = code.int()
    normal = ((code + 960) << 20).contiguous().view(torch.float32)
    return torch.where(code < 8, code.float() * (1. / 512.), normal)


def e4m3(x):
    return e4m3_value(e4m3_code(x.abs())).copysign(x)


@lru_cache(maxsize=8)
def causal_mask(device):
    return torch.ones((2048, 2048), dtype=torch.bool, device=device).triu_(1)


def attention(q, k, v, dropout):
    import torch_npu
    return torch_npu.npu_fusion_attention(
        q.contiguous(), k.contiguous(), v.contiguous(), q.size(2), "BSND",
        atten_mask=causal_mask(q.device), scale=q.size(-1)**-.5,
        keep_prob=1. - dropout, sparse_mode=2)[0]


@lru_cache(maxsize=None)
def _compiled(fn):
    import torchair
    from torch._dynamo import config
    config.cache_size_limit = max(64, config.cache_size_limit)
    return torch.compile(fn, backend=torchair.get_npu_backend(), dynamic=False, fullgraph=True)


def chunk_operator(fn, tensor):
    if graph_enabled(tensor):
        return _compiled(fn)
    return fn


def levels(code):
    mag = code.abs().float()
    value = torch.where(mag <= 4, mag * .5, torch.where(mag == 5, 3., torch.where(mag == 6, 4., 6.)))
    return value * code.sign()


def codes(x):
    a = x.abs()
    c = ((a > .25).int() + (a >= .75) + (a > 1.25) + (a >= 1.75)
         + (a > 2.5) + (a >= 3.5) + (a > 5.))
    return torch.where(x < 0, -c, c)


def row_search(group, scale_global, refit_global, radius, protect_zero):
    """Pure tensor subgraph shared by row-16 weight and activation searches."""
    peak = group.abs().amax(-1, keepdim=True)
    base = e4m3_code(peak / (6 * scale_global.clamp_min(1e-35)))
    scale = e4m3_value(base) * scale_global
    code = codes(group * scale.clamp_min(1e-35).reciprocal())
    target = torch.where(code != 0, group, 0.) if protect_zero else group
    best = (levels(code) * scale - target).square().sum(-1, keepdim=True)
    for offset in range(-radius, radius + 1):
        if offset:
            micro = e4m3_value((base + offset).clamp(1, 126))
            candidate = codes(target * (micro * refit_global).clamp_min(1e-35).reciprocal())
            candidate_scale = micro * scale_global
            cost = (levels(candidate) * candidate_scale - target).square().sum(-1, keepdim=True)
            take = cost < best
            code = torch.where(take, candidate, code)
            scale = torch.where(take, candidate_scale, scale)
            best = torch.minimum(best, cost)
    return code.to(torch.int8), scale


def fit_chunk(weights, base_codes, scale):
    # Each side has three candidates. Decode and compute its residual once,
    # then reuse it across the three candidates on the other side.
    values = weights.float().reshape(*scale.shape[:2], 8, 2)
    indices = base_codes.reshape_as(values).int()
    scale = scale.unsqueeze(-1)
    candidates = []
    for delta in (0, -1, 1):
        level = levels((indices + delta).clamp(-7, 7))
        rounded = level * scale
        err = torch.addcmul(values, level, scale, value=-1.)
        candidates.append((rounded.unbind(-1), err.unbind(-1)))
    best = torch.full_like(values[..., 0], torch.inf)
    left = right = offset = best
    for (ql, _), (el, _) in candidates:
        for (_, qr), (_, er) in candidates:
            b = .5 * (el + er)
            cost = .25 * (el - er).square() + .025 * b.square()
            win = cost < best
            left, right = torch.where(win, ql, left), torch.where(win, qr, right)
            offset = torch.where(win, b, offset)
            best = torch.minimum(best, cost)
    return torch.stack((left, right), -1).reshape_as(weights), offset.flatten(1)


def tetra_noise(z, seed):
    # Two's-complement int32 wrap is the modulo-2**32 step of this generator.
    signed_seed = (int(seed) + 2**31) % 2**32 - 2**31
    offset = torch.arange(0, z.numel(), 4, device=z.device, dtype=torch.int32)
    state = (signed_seed + offset * -1640531535) * 747796405 - 1403630843
    samples = []
    for _ in range(4):
        state = 1664525 * state + 1013904223
        samples.append(((state >> 9) & 0x7fffff).float() * (2.0 ** -23) - .5)
    return torch.stack(samples, -1).reshape_as(z)


def eden_estimate(group):
    initial = group.abs().amax(-1, keepdim=True) * (((17. / 16) * .93) / 6.)
    base = (initial.contiguous().view(torch.int32) & ~((1 << 19) - 1)).view(torch.float32)
    norm = group / base.clamp_min(1e-35)
    c = codes(norm)
    dot = (norm * levels(c)).sum(-1, keepdim=True)
    corr = torch.where(dot == 0, 1., norm.square().sum(-1, keepdim=True) / dot.clamp_min(1e-35))
    return c.to(torch.int8), (base * corr).bfloat16().float()


def eden_decode(code, scales, tensor_scale, noise):
    target = scales / tensor_scale.clamp_min(1e-35)
    bits = target.contiguous().view(torch.int32)
    mask = (1 << 20) - 1
    upper = (bits & mask) > noise
    rounded = torch.where(upper, bits | mask, bits & ~mask).view(torch.float32)
    micro = e4m3_value(e4m3_code(torch.where((target >= .015625) & (target <= 448), rounded, target)))
    return (levels(code) * (micro * tensor_scale)).bfloat16()


def tetra_chunk(groups, noise):
    peak = groups.abs().amax(-1, keepdim=True)
    outer = peak.amax(-2, keepdim=True) / 2688
    outer = torch.where(outer == 0, 1., outer)
    ratio = peak / outer / 6
    micro = e4m3_value(e4m3_code(torch.where(ratio == 0, 2.**-9, ratio)))
    scale = outer * micro
    z = groups / torch.where(scale != 0, scale, 1.)
    if noise is not None:
        a = z.abs()
        jittered = torch.where(a <= 2, (a + .5*noise).clamp(0, 2),
                               torch.where(a <= 4, (a + noise).clamp(2, 4), (a + 2*noise).clamp(4, 6)))
        z = jittered.copysign(z)
    code = codes(z)
    return levels(code).copysign(z) * scale, scale, code.abs().to(torch.uint8)


@lru_cache(maxsize=16)
def hadamard_order(width, device):
    if width == 16:
        return None
    if width != 128:
        raise ValueError("Expected RHT16 or RHT128")
    order = [base + 4*tile + j for base in (0, 64) for tile in range(4)
             for j in (0, 1, 2, 3, 16, 17, 18, 19, 32, 33, 34, 35, 48, 49, 50, 51)]
    return torch.tensor(order, device=device, dtype=torch.int32)


def butterfly(x, signed_first_column, order):
    width = signed_first_column.shape[0]
    work = x.reshape(-1, width).bfloat16().float() * signed_first_column.float()
    span = 1
    while span < width:
        pair = work.reshape(-1, 2, span)
        a, b = pair.unbind(1)
        work = torch.stack((a+b, a-b), 1).reshape(-1, width)
        span *= 2
    if order is not None:
        work = work.index_select(1, order)
    return work.reshape_as(x)


def rotated_estimate(x, first_column, order):
    rotated = butterfly(x, first_column, order)
    return eden_estimate(rotated.reshape(x.size(0), -1, 16))


def graph_enabled(x):
    return accelerated(x) and os.environ.get("ASCEND_GRAPH", "0") == "1"


def block_quantize(group, global_scale, tile, inherited, noise):
    peak = group.abs().amax(-1, keepdim=True)
    if tile == 16:
        chunks = peak.reshape(-1, 16, peak.size(1), 1)
        peak = chunks.amax(1, keepdim=True).expand_as(chunks).reshape_as(peak)
    scale = e4m3_value(e4m3_code(peak / (6 * global_scale.clamp_min(1e-35)))) * global_scale
    divisor = scale.clamp_min(1e-35)
    x = group / divisor if inherited else group * divisor.reciprocal()
    if noise is None:
        code = codes(x)
    else:
        a = x.abs()
        hi = 1 + (a > .5).int() + (a > 1.) + (a > 1.5) + (a > 2.) + (a > 3.) + (a > 4.)
        low = levels(hi - 1)
        code = hi - 1 + (noise < (a - low) / (levels(hi) - low))
        code = torch.where(x < 0, -code, code)
    return code.to(torch.int8), scale
