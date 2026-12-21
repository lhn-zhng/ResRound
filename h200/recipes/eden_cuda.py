"""Fused versions of the two MS-EDEN passes in core._eden for the CUDA trainer.

The FP4 payload is decoded to BF16, which also works on Hopper. See the
Quartet-II attribution in core.py and QUARTET-LICENSE.txt.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _sum16(values, GROUPS: tl.constexpr):
    # For a contiguous innermost reduction of 16 floats, the PyTorch CUDA
    # reference combines neighbors at offsets 1, 2, 4, 8 in that order.
    even, odd = tl.split(values.reshape(GROUPS, 8, 2))
    even, odd = tl.split((even + odd).reshape(GROUPS, 4, 2))
    even, odd = tl.split((even + odd).reshape(GROUPS, 2, 2))
    even, odd = tl.split(even + odd)
    return even + odd


@triton.jit
def _decode(code):
    magnitude = tl.abs(code).to(tl.float32)
    value = tl.where(magnitude <= 4, 0.5 * magnitude,
                     tl.where(magnitude == 5, 3., tl.where(magnitude == 6, 4., 6.)))
    return tl.where(code < 0, -value, value)


@triton.jit
def _estimate_values(x, GROUPS: tl.constexpr, HALF_UNITS: tl.constexpr = False):
    initial = tl.max(tl.abs(x), 1) * (((17. / 16) * .93) / 6.)
    base = (initial.to(tl.int32, bitcast=True) & ~((1 << 19) - 1)).to(tl.float32, bitcast=True)
    normalized = tl.div_rn(x, tl.maximum(base[:, None], 1e-35))
    a = tl.abs(normalized)
    code = ((a > .25).to(tl.int32) + (a >= .75) + (a > 1.25) + (a >= 1.75)
            + (a > 2.5) + (a >= 3.5) + (a > 5.))
    code = tl.where(normalized < 0, -code, code)
    levels = _decode(code)
    dot = _sum16(normalized * levels, GROUPS)
    energy = _sum16(normalized * normalized, GROUPS)
    correction = tl.where(dot == 0., 1., tl.div_rn(energy, tl.maximum(dot, 1e-35)))
    if HALF_UNITS:
        code = (2. * levels).to(tl.int32)
    return code, (base * correction).to(tl.bfloat16)


@triton.jit
def _estimate(X, Codes, Scales, num_groups, GROUPS: tl.constexpr):
    group = tl.program_id(0) * GROUPS + tl.arange(0, GROUPS)
    index = group[:, None] * 16 + tl.arange(0, 16)[None, :]
    x = tl.load(X + index, mask=group[:, None] < num_groups, other=0.)
    code, scale = _estimate_values(x, GROUPS)
    tl.store(Scales + group, scale, mask=group < num_groups)
    tl.store(Codes + index, code.to(tl.int8), mask=group[:, None] < num_groups)


@triton.jit(do_not_specialize=["seed"])
def _noise(Noise, seed, groups_per_row, BLOCK: tl.constexpr):
    # Matches the source CTA's scale RNG: 8 adjacent groups share two Philox
    # calls, selecting high or low halfwords according to the row group.
    g = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    key = seed.to(tl.uint64) + (g % 8 >= 4).to(tl.uint64)
    c0 = (g // 8 % 8).to(tl.uint32)
    c1 = (g // 64).to(tl.uint32)
    zero = tl.full((BLOCK,), 0, tl.uint32)
    r0, r1, r2, r3 = tl.philox(key, c0, c1, zero, zero)
    lane = g % 4
    word = tl.where(lane < 2, tl.where(lane == 0, r0, r1), tl.where(lane == 2, r2, r3))
    tl.store(Noise + g, (word & 0xffff) << 4, mask=g < groups_per_row)
    tl.store(Noise + groups_per_row + g, (word >> 16) << 4, mask=g < groups_per_row)


@triton.jit
def _decode_tile(Codes, Scales, MaxScale, Noise, Out, num_groups, groups_per_row, pid,
                 GROUPS: tl.constexpr, HALF_UNITS: tl.constexpr):
    group = pid * GROUPS + tl.arange(0, GROUPS)
    index = group[:, None] * 16 + tl.arange(0, 16)[None, :]
    scale = tl.load(Scales + group, mask=group < num_groups, other=0.).to(tl.float32)
    global_scale = tl.load(MaxScale).to(tl.float32) * (1. / 256.)
    target = tl.div_rn(scale, tl.maximum(global_scale, 1e-35))
    bits = target.to(tl.int32, bitcast=True)
    noise_index = ((group // groups_per_row // 32) % 2) * groups_per_row + group % groups_per_row
    noise = tl.load(Noise + noise_index)
    mask = (1 << 20) - 1
    rounded_bits = tl.where((bits & mask) > noise, bits | mask, bits & ~mask)
    rounded = tl.where((target >= .015625) & (target <= 448),
                       rounded_bits.to(tl.float32, bitcast=True), target)
    micro = tl.minimum(tl.maximum(rounded, 0.), 448.).to(tl.float8e4nv).to(tl.float32)
    codes = tl.load(Codes + index, mask=group[:, None] < num_groups, other=0).to(tl.int32)
    if HALF_UNITS:
        value = codes.to(tl.float32) * .5
    else:
        value = _decode(codes)
    tl.store(Out + index, value * (micro * global_scale)[:, None],
             mask=group[:, None] < num_groups)


@triton.jit
def _finish(Codes, Scales, MaxScale, Noise, Out, num_groups, groups_per_row, GROUPS: tl.constexpr):
    _decode_tile(Codes, Scales, MaxScale, Noise, Out, num_groups, groups_per_row,
                 tl.program_id(0), GROUPS, False)


def scale_noise(seed, groups, device):
    noise = torch.empty((2, groups), dtype=torch.int32, device=device)
    _noise[(triton.cdiv(groups, 128),)](noise, seed, groups, BLOCK=128)
    return noise


def eden(x, seed):
    groups = x.numel() // 16
    codes = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty(groups, device=x.device, dtype=torch.bfloat16)
    launch = (triton.cdiv(groups, 64),)
    _estimate[launch](x, codes, scales, groups, GROUPS=64, enable_fp_fusion=False)
    return finish_eden(codes, scales, seed)


def finish_eden(codes, scales, seed):
    groups_per_row = codes.shape[1] // 16
    groups = scales.numel()
    out = torch.empty_like(codes, dtype=torch.bfloat16)
    launch = (triton.cdiv(groups, 64),)
    maximum = scales.amax()
    noise = scale_noise(seed, groups_per_row, codes.device)
    _finish[launch](codes, scales, maximum, noise, out, groups, groups_per_row, GROUPS=64,
                    enable_fp_fusion=False)
    return out
