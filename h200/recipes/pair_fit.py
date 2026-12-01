"""Decoded-output variant of the original native_reference/pair_offset_wide.py fitter."""
import torch
import triton
import triton.language as tl

from ..native_reference.joint_fit import _codes, _level


@triton.jit
def _neighbor(code, index: tl.constexpr):
    delta = 0 if index == 0 else (-1 if index == 1 else 1)
    candidate = tl.minimum(7, tl.maximum(-7, code + delta))
    level = _level(tl.abs(candidate))
    return tl.where(candidate < 0, -level, level)


@triton.jit
def _pair_fit(W, CODES, SCALE, PRIMARY_GLOBAL, WIDE_GLOBAL, MAIN, TAIL, EFFECTIVE,
              N, K: tl.constexpr, W_ROW: tl.constexpr, W_COL: tl.constexpr,
              C_ROW: tl.constexpr, C_COL: tl.constexpr, S_ROW: tl.constexpr,
              S_COL: tl.constexpr, GROUPS: tl.constexpr, PACKED: tl.constexpr, EFFECTIVE_ONLY: tl.constexpr):
    # Each group owns 32 main weights and all 16 coefficients of its tail scale.
    group = tl.program_id(0).to(tl.int64) * GROUPS + tl.arange(0, GROUPS)
    pair = group[:, None] * 16 + tl.arange(0, 16)[None, :]
    col = (2 * pair) % K
    row = (2 * pair) // K
    valid = row < N
    w_addr = row * W_ROW + col * W_COL
    c_addr = row * C_ROW + col * C_COL
    left = tl.load(W + w_addr, mask=valid, other=0.).to(tl.float32)
    right = tl.load(W + w_addr + W_COL, mask=valid, other=0.).to(tl.float32)
    left_code = tl.load(CODES + c_addr, mask=valid, other=0).to(tl.int32)
    right_code = tl.load(CODES + c_addr + C_COL, mask=valid, other=0).to(tl.int32)
    old_scale = tl.load(SCALE + row * S_ROW + (col // 16) * S_COL, mask=valid, other=0.)
    wide_global = tl.load(WIDE_GLOBAL)
    microscale = tl.div_rn(old_scale, tl.maximum(tl.load(PRIMARY_GLOBAL), 1.e-35))
    scale = tl.minimum(448., tl.maximum(0., microscale)).to(tl.float8e4nv).to(tl.float32) * wide_global

    best = tl.full((GROUPS, 16), float("inf"), tl.float32)
    chosen_left, chosen_right, chosen_offset = left, right, left
    for li in tl.static_range(3):
        llevel = _neighbor(left_code, li)
        # Exactly one rounding of W-level*scale, as in the reference FP64 intermediate.
        le = tl.fma(-llevel, scale, left)
        for ri in tl.static_range(3):
            rlevel = _neighbor(right_code, ri)
            re = tl.fma(-rlevel, scale, right)
            offset = .5 * (le + re)
            diff = le - re
            # Keep the eager FP32 score and first-candidate tie order. The
            # launch disables implicit FMA; only the two residuals use FMA.
            cost = .25 * (diff * diff) + .025 * (offset * offset)
            take = cost < best
            chosen_left = tl.where(take, llevel * scale, chosen_left)
            chosen_right = tl.where(take, rlevel * scale, chosen_right)
            chosen_offset = tl.where(take, offset, chosen_offset)
            best = tl.minimum(best, cost)

    main_left = chosen_left.to(tl.bfloat16).to(tl.float32)
    main_right = chosen_right.to(tl.bfloat16).to(tl.float32)
    values = (chosen_offset.to(tl.bfloat16).to(tl.float32) * 2.).to(tl.bfloat16).to(tl.float32)
    peak = tl.max(tl.abs(values), 1)
    ratio = tl.div_rn(peak, 6. * tl.maximum(wide_global, 1.e-35))
    tail_scale = tl.minimum(448., tl.maximum(0., ratio)).to(tl.float8e4nv).to(tl.float32) * wide_global
    normalized = tl.div_rn(values, tl.maximum(tail_scale[:, None], 1.e-35))
    magnitude = _level(_codes(tl.abs(normalized))) * tail_scale[:, None]
    tail = tl.where((normalized < 0.) & (magnitude != 0.), -magnitude, magnitude).to(tl.bfloat16)
    half_tail = .5 * tail.to(tl.float32)
    if not EFFECTIVE_ONLY:
        if PACKED:
            start = row * (K + K // 2)
            tl.store(MAIN + start + col, main_left, mask=valid)
            tl.store(MAIN + start + col + 1, main_right, mask=valid)
            tl.store(MAIN + start + K + col // 2, tail, mask=valid)
        else:
            tl.store(MAIN + 2 * pair, main_left, mask=valid)
            tl.store(MAIN + 2 * pair + 1, main_right, mask=valid)
            tl.store(TAIL + pair, tail, mask=valid)
    tl.store(EFFECTIVE + 2 * pair, main_left + half_tail, mask=valid)
    tl.store(EFFECTIVE + 2 * pair + 1, main_right + half_tail, mask=valid)


def fit_pairs(weights, primary, *, packed=False, peak=None, effective_only=False):
    rows, cols = weights.shape
    effective = torch.empty((rows, cols), device=weights.device, dtype=torch.bfloat16)
    if effective_only:
        main = tail = effective
    else:
        main = torch.empty((rows, cols + cols // 2 if packed else cols), device=weights.device, dtype=torch.bfloat16)
        tail = main if packed else torch.empty((rows, cols // 2), device=weights.device, dtype=torch.bfloat16)
    wide_global = (weights.abs().amax().float() if peak is None else peak) * (1. / 2688.)
    groups = 16
    grid = (triton.cdiv(rows * (cols // 32), groups),)
    with torch.cuda.device(weights.device):
        _pair_fit[grid](weights, primary.codes, primary.scale, primary.global_scale, wide_global,
                        main, tail, effective, rows, cols, *weights.stride(), *primary.codes.stride(),
                        primary.scale.stride(0), primary.scale.stride(1), groups, packed, effective_only,
                        enable_fp_fusion=False)
    if effective_only:
        return effective
    return (main, effective) if packed else (main, tail, effective)
