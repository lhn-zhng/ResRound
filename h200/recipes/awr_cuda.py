"""Fixed-scale AWR proposals. The Gram products and full-row guard stay in PyTorch FP32."""
import torch
import triton
import triton.language as tl

from ..native_reference.joint_fit import _level


@triton.jit
def _decode_sample(CODE, SCALE, OUT, WIDTH: tl.constexpr, CS: tl.constexpr, SS: tl.constexpr,
                   N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    row, col = (i // WIDTH).to(tl.int64), i % WIDTH
    code = tl.load(CODE + row * CS + col, i < N, 0).to(tl.int32)
    scale = tl.load(SCALE + row * SS + col // 16, i < N, 0.)
    level = _level(tl.abs(code))
    tl.store(OUT + i, tl.where(code < 0, -level, level) * scale, i < N)


def decode_sample(codes, scales):
    rows, width = codes.shape
    result = torch.empty((rows, width), dtype=torch.float32, device=codes.device)
    _decode_sample[(triton.cdiv(result.numel(), 256),)](
        codes, scales, result, width, codes.stride(0), scales.stride(0),
        result.numel(), 256, enable_fp_fusion=False)
    return result


@triton.jit
def _prepare(W, CODE, SCALE, Q, ERR, DELTA, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    w = tl.load(W + i, i < N, 0.).to(tl.float32)
    code = tl.abs(tl.load(CODE + i, i < N, 0).to(tl.int32))
    scale = tl.load(SCALE + i // 16, i < N, 0.)
    mag = tl.div_rn(tl.abs(w), tl.maximum(scale, 1.e-35))
    # torch.bucketize with left and right insertion, clamped to valid codes.
    upper = ((mag > 0.).to(tl.int32) + (mag > .5) + (mag > 1.)
             + (mag > 1.5) + (mag > 2.) + (mag > 3.) + (mag > 4.))
    lower = ((mag >= .5).to(tl.int32) + (mag >= 1.) + (mag >= 1.5)
             + (mag >= 2.) + (mag >= 3.) + (mag >= 4.) + (mag >= 6.))
    upper = tl.where(mag != mag, 7, upper)
    lower = tl.where(mag != mag, 7, lower)
    other = tl.where(code == lower, upper, lower)
    sign = w.to(tl.int32, bitcast=True) & -2147483648
    q = (_level(code).to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True) * scale
    alt = (_level(other).to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True) * scale
    tl.store(Q + i, q, i < N)
    tl.store(ERR + i, q - w, i < N)
    tl.store(DELTA + i, alt - q, i < N)


@triton.jit
def _propose(DELTA, RESIDUAL, DIAG, ERR, FIRST, OUTPUT,
             GROUPS: tl.constexpr, SR: tl.constexpr, SG: tl.constexpr, SK: tl.constexpr,
             DG: tl.constexpr, DK: tl.constexpr, SECOND: tl.constexpr):
    group = tl.program_id(0)
    row, block = group // GROUPS, group % GROUPS
    lane = tl.arange(0, 128)
    offset = group * 128 + lane
    delta = tl.load(DELTA + offset)
    residual = tl.load(RESIDUAL + row * SR + block * SG + lane * SK)
    diag = tl.load(DIAG + block * DG + lane * DK)
    active = delta != 0.
    if SECOND:
        previous = tl.load(FIRST + group)
        # Encode a rejected first proposal as index + 128. Its lane is
        # still masked by the second min, as it is in the torch reference.
        active = active & (lane != (previous % 128))
    cost = tl.where(active, ((2. * delta) * residual) + ((delta * delta) * diag), float("inf"))
    # min(dim=-1) returns the first NaN or the first lane tied at the minimum.
    nan_index = tl.min(tl.where(cost != cost, lane, 128), axis=0)
    best = tl.min(cost, axis=0)
    index = tl.min(tl.where(cost == best, lane, 128), axis=0)
    index = tl.where(nan_index < 128, nan_index, index)
    take = (nan_index == 128) & (best < 0.)
    change = tl.where(take & (lane == index), delta, 0.)
    if SECOND:
        change = tl.where(lane == previous, delta, change)
        tl.store(OUTPUT + offset, change)
    else:
        tl.store(FIRST + group, tl.where(take, index, index + 128))
        tl.store(OUTPUT + offset, tl.load(ERR + offset) + change)


@triton.jit
def _finish(Q, CHANGE, OLD, NEW, OUTPUT, WIDTH: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < N
    before = tl.load(OLD + i // WIDTH, valid, 0.)
    after = tl.load(NEW + i // WIDTH, valid, 0.)
    margin = (64. * 1.1920928955078125e-7) * tl.maximum(1., tl.maximum(before, after))
    base = tl.load(Q + i, valid, 0.)
    proposed = base + tl.load(CHANGE + i, valid, 0.)
    tl.store(OUTPUT + i, tl.where(after < before - margin, proposed, base), valid)


def _refine_rows(w, codes, scales, x, gram, diagonal, rounded):
    """Process the reference's original row chunk without changing GEMM dimensions."""
    rows, width = w.shape
    groups = width // 128
    shape = (rows, groups, 128)
    q, error, delta, work = [torch.empty(shape, dtype=torch.float32, device=w.device)
                             for _ in range(4)]
    first = torch.empty((rows, groups), dtype=torch.int32, device=w.device)
    grid = (triton.cdiv(w.numel(), 256),)
    _prepare[grid](w, codes, scales, q, error, delta, w.numel(), 256, enable_fp_fusion=False)
    for second in (False, True):
        residual = torch.einsum("bij,rbj->rbi", gram, work if second else error)
        _propose[(rows * groups,)](delta, residual, diagonal, error, first, work,
                                   groups, *residual.stride(), *diagonal.stride(), second,
                                   enable_fp_fusion=False)
    old = x @ error.flatten(1).T
    new = old + x @ work.flatten(1).T
    _finish[grid](q, work, old.square().sum(0), new.square().sum(0), rounded, width,
                  w.numel(), 256, enable_fp_fusion=False)


def refine_weight(weight, nearest, x, gram, diagonal):
    result = torch.empty_like(weight)
    for start in range(0, weight.shape[0], 128):
        rows = slice(start, start + 128)
        _refine_rows(weight[rows], nearest.codes[rows], nearest.scale[rows],
                     x, gram, diagonal, result[rows])
    return result
