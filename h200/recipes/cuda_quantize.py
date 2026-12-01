"""Decoded Hopper NVFP4 using the source kernel's E2M1 code and level rules."""
import torch
import triton
import triton.language as tl

from ..native_reference.joint_fit import _codes, _level


@triton.jit
def _maximum(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _sum16(x, TILE: tl.constexpr, GROUPS: tl.constexpr):
    # ATen reduces adjacent lanes at offsets 1, 2, 4, 8. A backend-selected
    # sum tree can flip a strict '<' comparison between nearby scales.
    a, b = tl.split(tl.reshape(x, (TILE, GROUPS, 8, 2)))
    a, b = tl.split(tl.reshape(a + b, (TILE, GROUPS, 4, 2)))
    a, b = tl.split(tl.reshape(a + b, (TILE, GROUPS, 2, 2)))
    a, b = tl.split(tl.reshape(a + b, (TILE, GROUPS, 2)))
    return a + b


@triton.jit
def _quantize_blocks(
    X, GLOBAL, REFIT, VALUE, CODE, SCALE, NOISE,
    ROWS: tl.constexpr, COLS: tl.constexpr,
    XS0: tl.constexpr, XS1: tl.constexpr, VS0: tl.constexpr, VS1: tl.constexpr,
    TILE: tl.constexpr, RADIUS: tl.constexpr, PROTECT_ZERO: tl.constexpr,
    INHERITED: tl.constexpr, FOUR_SIX: tl.constexpr, STOCHASTIC: tl.constexpr, GROUPS: tl.constexpr,
    METADATA: tl.constexpr, DECODE: tl.constexpr,
):
    # Each row gets a scale per 16 adjacent channels. Tile-16 weights reuse the
    # maximum over 16 adjacent rows as well. Padded lanes contribute zeros.
    pid = tl.program_id(0)
    column_tiles = tl.cdiv(COLS, GROUPS * 16)
    row = (pid // column_tiles) * TILE + tl.arange(0, TILE)
    group = (pid % column_tiles) * GROUPS + tl.arange(0, GROUPS)
    col = group[:, None] * 16 + tl.arange(0, 16)[None, :]
    valid = (row[:, None, None] < ROWS) & (col[None, :, :] < COLS)
    x = tl.load(X + row[:, None, None].to(tl.int64) * XS0 + col[None, :, :].to(tl.int64) * XS1,
                mask=valid, other=0.).to(tl.float32)
    magnitude = tl.abs(x)
    peak = tl.reduce(magnitude, 2, _maximum)
    if TILE == 16:
        peak = tl.broadcast_to(tl.reduce(peak, 0, _maximum)[None, :], (TILE, GROUPS))
    global_scale = tl.load(GLOBAL)
    safe_global = _maximum(global_scale, 1.e-35)
    base = tl.minimum(tl.div_rn(peak, 6. * safe_global), 448., propagate_nan=tl.PropagateNan.ALL).to(tl.float8e4nv)
    scale = base.to(tl.float32) * global_scale
    safe_scale = _maximum(scale, 1.e-35)
    if INHERITED:
        norm = tl.div_rn(magnitude, safe_scale[:, :, None])
    else:
        norm = magnitude * tl.div_rn(1., safe_scale)[:, :, None]
    if STOCHASTIC:
        # torch.searchsorted(levels, abs(x)), clamped to [1,7].
        hi = (1 + (norm > .5).to(tl.int32) + (norm > 1.) + (norm > 1.5)
              + (norm > 2.) + (norm > 3.) + (norm > 4.))
        hi = tl.where(norm != norm, 7, hi)
        lo = hi - 1
        # Intervals have widths .5, 1, 1 and 2. Power-of-two multiplication
        # keeps the same FP32 rounding as division by the corresponding width.
        probability = (norm - _level(lo)) * tl.where(hi <= 4, 2., tl.where(hi == 7, .5, 1.))
        offsets = row[:, None, None].to(tl.int64) * tl.cdiv(COLS, 16) * 16 + col[None, :, :]
        noise = tl.load(NOISE + offsets, mask=valid, other=0.)
        code = lo + (noise < probability).to(tl.int32)
    else:
        code = _codes(norm)

    if RADIUS > 0 or FOUR_SIX:
        target = magnitude
        if PROTECT_ZERO:
            target = tl.where(code != 0, target, 0.)
        err = _level(code) * scale[:, :, None] - target
        best = _sum16(err * err, TILE, GROUPS)
        refit = tl.load(REFIT)
        for offset in tl.static_range(-RADIUS, RADIUS + 1):
            if FOUR_SIX or offset != 0:
                if FOUR_SIX:
                    alt = tl.minimum(tl.div_rn(peak, 4. * safe_global), 448., propagate_nan=tl.PropagateNan.ALL).to(tl.float8e4nv)
                else:
                    bits = base.to(tl.uint8, bitcast=True).to(tl.int32) + offset
                    bits = tl.minimum(126, tl.maximum(1, bits)).to(tl.uint8)
                    alt = bits.to(tl.float8e4nv, bitcast=True)
                scale_value = alt.to(tl.float32)
                cand_scale = scale_value * global_scale
                inv = tl.div_rn(1., _maximum(scale_value * refit, 1.e-35))
                candidate = _codes(target * inv[:, :, None])
                err = _level(candidate) * cand_scale[:, :, None] - target
                loss = _sum16(err * err, TILE, GROUPS)
                take = loss < best
                code = tl.where(take[:, :, None], candidate, code)
                scale = tl.where(take, cand_scale, scale)
                best = tl.minimum(best, loss, propagate_nan=tl.PropagateNan.ALL)

    signed = tl.where(x < 0., -code, code)
    out = row[:, None, None].to(tl.int64) * VS0 + col[None, :, :].to(tl.int64) * VS1
    if DECODE:
        level = _level(code)
        value = tl.where(signed < 0, -level, level) * scale[:, :, None]
        tl.store(VALUE + out, value, mask=valid)
    if METADATA:
        tl.store(CODE + out, signed, mask=valid)
        scales_per_row = tl.cdiv(COLS, 16)
        tl.store(SCALE + row[:, None].to(tl.int64) * scales_per_row + group[None, :], scale,
                 mask=(row[:, None] < ROWS) & (group[None, :] < scales_per_row))


def quantize_blocks(x, global_scale, refit, tile, radius, protect_zero, inherited, four_six, stochastic, metadata=True, decode=True):
    rows, cols = x.shape
    values = torch.empty_like(x, dtype=torch.bfloat16) if decode else None
    codes = torch.empty_like(x, dtype=torch.int8) if metadata else None
    nscales = triton.cdiv(cols, 16)
    scales = torch.empty((rows, nscales, 1), device=x.device, dtype=torch.float32) if metadata else None
    groups = 32 if tile == 1 else 8
    layout = values if decode else codes
    padded_cols = nscales * 16
    # The reference draws uniform FP32 noise in contiguous padded chunks.
    # Keep its launch boundaries (and hence Philox offsets) so checkpoint
    # replay and the global torch CUDA RNG stream remain identical.
    rng_rows = max(16, (2**20 // padded_cols // 16) * 16) if stochastic else rows
    step = rng_rows * 8 if stochastic else rows
    with torch.cuda.device(x.device):
        if stochastic:
            noise = torch.empty((min(step, rows), nscales, 16), device=x.device, dtype=torch.float32)
        else:
            noise = x
        for start in range(0, rows, step):
            end = min(rows, start + step)
            n = end - start
            if stochastic:
                for row in range(0, n, rng_rows):
                    # Keep the reference draw sizes in the same order while
                    # amortizing the quantization launch over several draws.
                    rand = noise[row:min(row + rng_rows, n)]
                    torch.rand(rand.shape, out=rand)
            grid = (triton.cdiv(cols, 16 * groups) * triton.cdiv(n, tile),)
            _quantize_blocks[grid](
                x[start:end], global_scale, refit, values[start:end] if decode else x,
                codes[start:end] if metadata else x,
                scales[start:end] if metadata else x, noise, n, cols, *x.stride(), *layout.stride(),
                tile, radius, protect_zero, inherited, four_six, stochastic, groups, metadata, decode,
                enable_fp_fusion=False,
            )
    return values, codes, scales
