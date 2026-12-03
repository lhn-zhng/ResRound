"""910B primitives. E4M3 values are represented by their integer code on this device."""
from functools import lru_cache
import os

import torch


def accelerated(x):
    return x.device.type == "npu" and os.environ.get("ASCEND_ACCEL", "1") == "1"


def replay_optimized(x):
    return accelerated(x) and os.environ.get("ASCEND_REPLAY_OPT", "1") == "1"


def step_optimized(x):
    return replay_optimized(x) and os.environ.get("ASCEND_STEP_OPT", "1") == "1"


def backward_optimized(x):
    return step_optimized(x) and os.environ.get("ASCEND_BACKWARD_OPT", "1") == "1"


def qdq_mode(x):
    if not accelerated(x) or graph_enabled(x):
        return "reference"
    return os.environ.get("ASCEND_QDQ", "direct")


@lru_cache(maxsize=16)
def _byte_values(device):
    # Built once on CPU. All 256 byte patterns follow the original decoder.
    return _decode_bits(torch.arange(256, dtype=torch.int32)).to(device)


def e4m3_code(magnitude):
    # Round FP32 to nearest-even, saturating at E4M3FN's last finite code.
    x = magnitude.float().clamp(0, 448).contiguous()
    bits = x.view(torch.int32)
    normal = ((bits + 0x7ffff + ((bits >> 20) & 1)) >> 20) - 960
    return torch.where(x < 2.0**-6, (x * 512).round().int(), normal)


def _decode_bits(code):
    code = code.int()
    normal = ((code + 960) << 20).contiguous().view(torch.float32)
    return torch.where(code < 8, code.float() * (1. / 512.), normal)


def e4m3_value(code):
    mode = qdq_mode(code)
    if mode == "triton" and code.numel() and code.is_contiguous():
        from .fused_qdq import decode
        return decode(code)
    if mode != "reference" and code.dtype == torch.uint8:
        return torch.index_select(_byte_values(code.device), 0, code.reshape(-1).int()).reshape(code.shape)
    return _decode_bits(code)


def round_micro(x):
    if qdq_mode(x) == "reference":
        return e4m3_value(e4m3_code(x))
    x = x.float().clamp(0, 448).contiguous()
    bits = x.view(torch.int32)
    normal = ((bits + 0x7ffff + ((bits >> 20) & 1)) & ~0xfffff).view(torch.float32)
    return torch.where(x < .015625, (x * 512).round() * (1. / 512.), normal)


def e4m3(x):
    return round_micro(x.abs()).copysign(x)


def round_e2(x, noise=None):
    # Neighbor spacings for E2M1 are 1/2, 1 and 2. Powers of two are exact.
    a = x.abs()
    spacing = torch.where(a < 2., .5, torch.where(a < 4., 1., 2.))
    units = a.clamp(max=6.) / spacing
    if noise is None:
        value = units.round() * spacing
    else:
        lo = units.floor()
        value = (lo + (noise < units - lo)) * spacing
    return torch.where(a > 0., value.copysign(x), 0.) + 0.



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
    return value * code.int().sign()


def codes(x):
    a = x.abs()
    c = ((a > .25).int() + (a >= .75) + (a > 1.25) + (a >= 1.75)
         + (a > 2.5) + (a >= 3.5) + (a > 5.))
    return torch.where(x < 0, -c, c)


def row_search(group, scale_global, refit_global, radius, protect_zero, *, record=False):
    """Pure tensor subgraph shared by row-16 weight and activation searches."""
    peak = group.abs().amax(-1, keepdim=True)
    base = e4m3_code(peak / (6 * scale_global.clamp_min(1e-35)))
    if record:
        winner = base + 128  # The initial code uses a different FP32 global factor.
    scale = e4m3_value(base) * scale_global
    direct = qdq_mode(group) != "reference"
    normalized = group * scale.clamp_min(1e-35).reciprocal()
    code = round_e2(normalized) if direct else codes(normalized)
    target = torch.where(code != 0, group, 0.) if protect_zero else group
    value = code if direct else levels(code)
    best = (value * scale - target).square().sum(-1, keepdim=True)
    for offset in range(-radius, radius + 1):
        if offset:
            candidate_micro = (base + offset).clamp(1, 126)
            micro = e4m3_value(candidate_micro)
            normalized = target * (micro * refit_global).clamp_min(1e-35).reciprocal()
            candidate = round_e2(normalized) if direct else codes(normalized)
            candidate_scale = micro * scale_global
            value = candidate if direct else levels(candidate)
            cost = (value * candidate_scale - target).square().sum(-1, keepdim=True)
            take = cost < best
            code = torch.where(take, candidate, code)
            scale = torch.where(take, candidate_scale, scale)
            best = torch.minimum(best, cost)
            if record:
                winner = torch.where(take, candidate_micro, winner)
    if direct:
        # Encode only the winning level for each element.
        mag = code.abs()
        index = torch.where(mag <= 2., 2. * mag, torch.where(mag == 6., 7., mag + 2.))
        code = index.copysign(code)
    if record:
        return code.to(torch.int8), scale, winner.to(torch.uint8)
    return code.to(torch.int8), scale


def _fit_error(values, level, scale):
    if values.device.type == "cpu":
        return (values.double() - level.double() * scale.double()).float()
    return torch.addcmul(values, level, scale, value=-1.)


def _fit_pairs(weights, base_codes, scale, record):
    # Each side has three candidates. Decode and compute its residual once,
    # then reuse it across the three candidates on the other side.
    values = weights.float().reshape(*scale.shape[:2], 8, 2)
    indices = base_codes.reshape_as(values).int()
    scale = scale.unsqueeze(-1)
    candidates = []
    for delta in (0, -1, 1):
        level = levels((indices + delta).clamp(-7, 7))
        rounded = level * scale
        err = _fit_error(values, level, scale)
        candidates.append((rounded.unbind(-1), err.unbind(-1)))
    best = torch.full_like(values[..., 0], torch.inf)
    left = right = offset = best
    if record:
        choice = torch.full_like(best, 15, dtype=torch.uint8)
    for i, ((ql, _), (el, _)) in enumerate(candidates):
        for j, ((_, qr), (_, er)) in enumerate(candidates):
            b = .5 * (el + er)
            cost = .25 * (el - er).square() + .025 * b.square()
            win = cost < best
            left, right = torch.where(win, ql, left), torch.where(win, qr, right)
            offset = torch.where(win, b, offset)
            if record:
                choice = torch.where(win, 4 * i + j, choice)
            best = torch.minimum(best, cost)
    packed = None
    if record:
        nibble = choice.reshape(weights.size(0), -1, 2).int()
        packed = (nibble[..., 0] | (nibble[..., 1] << 4)).to(torch.uint8)
    return torch.stack((left, right), -1).reshape_as(weights), offset.flatten(1), packed


def fit_chunk(weights, base_codes, scale):
    return _fit_pairs(weights, base_codes, scale, False)[:2]


def _replay_pairs(weights, base_codes, scale, packed):
    byte = packed.int()
    pair = torch.stack((byte & 15, byte >> 4), -1).reshape(*scale.shape[:2], 8)
    sides = torch.stack((pair >> 2, pair & 3), -1)
    delta = (sides >> 1) - (sides & 1)
    level = levels((base_codes.int().reshape_as(delta) + delta).clamp(-7, 7))
    scale = scale.unsqueeze(-1)
    error = _fit_error(weights.float().reshape_as(level), level, scale)
    offset = .5 * (error[..., 0] + error[..., 1])
    # The reference keeps infinity when no candidate beats its initial cost.
    main = (level * scale).masked_fill((pair == 15).unsqueeze(-1), torch.inf)
    return main.reshape_as(weights), offset.masked_fill(pair == 15, torch.inf).flatten(1)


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


def eden_estimate(group, compact=False):
    initial = group.abs().amax(-1, keepdim=True) * (((17. / 16) * .93) / 6.)
    base = (initial.contiguous().view(torch.int32) & ~((1 << 19) - 1)).view(torch.float32)
    norm = group / base.clamp_min(1e-35)
    if compact and qdq_mode(group) != "reference":
        decoded = round_e2(norm)
    else:
        c = codes(norm)
        decoded = levels(c)
    dot = (norm * decoded).sum(-1, keepdim=True)
    corr = torch.where(dot == 0, 1., norm.square().sum(-1, keepdim=True) / dot.clamp_min(1e-35))
    scale = (base * corr).bfloat16()
    if compact:
        return (2 * decoded).to(torch.int8), scale
    return c.to(torch.int8), scale.float()


def eden_decode(code, scales, tensor_scale, noise, compact=False, direct_scale=False):
    target = scales.float() / tensor_scale.clamp_min(1e-35)
    bits = target.contiguous().view(torch.int32)
    mask = (1 << 20) - 1
    upper = (bits & mask) > noise
    if direct_scale:
        # EDEN divides by max(scale)/256. Every normal target is in E4M3 range.
        # Rounding the low 20 bits directly gives its decoded FP32 value.
        normal = ((bits & ~mask) + (upper.int() << 20)).view(torch.float32)
        micro = torch.where(target < .015625, (target * 512).round() * (1. / 512.), normal)
    else:
        rounded = torch.where(upper, bits | mask, bits & ~mask).view(torch.float32)
        micro = round_micro(torch.where((target >= .015625) & (target <= 448), rounded, target))
    decoded = code.float() * .5 if compact else levels(code)
    return (decoded * (micro * tensor_scale)).bfloat16()


def tetra_chunk(groups, noise):
    peak = groups.abs().amax(-1, keepdim=True)
    outer = peak.amax(-2, keepdim=True) / 2688
    outer = torch.where(outer == 0, 1., outer)
    ratio = peak / outer / 6
    micro = round_micro(torch.where(ratio == 0, 2.**-9, ratio))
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


def rotated_estimate(x, first_column, order, compact=False):
    rotated = butterfly(x, first_column, order)
    return eden_estimate(rotated.reshape(x.size(0), -1, 16), compact)


def graph_enabled(x):
    return accelerated(x) and os.environ.get("ASCEND_GRAPH", "0") == "1"


def row_values(group, global_scale, inherited, noise):
    peak = group.abs().amax(-1, keepdim=True)
    scale = round_micro(peak / (6 * global_scale.clamp_min(1e-35))) * global_scale
    divisor = scale.clamp_min(1e-35)
    x = group / divisor if inherited else group * divisor.reciprocal()
    return (round_e2(x, noise) * scale).bfloat16()


def block_quantize(group, global_scale, tile, inherited, noise):
    peak = group.abs().amax(-1, keepdim=True)
    if tile == 16:
        chunks = peak.reshape(-1, 16, peak.size(1), 1)
        peak = chunks.amax(1, keepdim=True).expand_as(chunks).reshape_as(peak)
    scale = round_micro(peak / (6 * global_scale.clamp_min(1e-35))) * global_scale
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


def eden_thresholds(seed, groups, device):
    """Generate all (CTA block, seed) Philox counters in parallel on the host."""
    import numpy as np
    blocks = np.arange((groups + 7) // 8, dtype=np.uint64)[:, None]
    keys = np.array([seed % 2**64, (seed + 1) % 2**64], dtype=np.uint64)
    mask = np.uint64(0xffffffff)
    k0, k1 = keys & mask, keys >> 32
    r0, l0 = blocks % 8, blocks // 8
    r1 = l1 = np.zeros_like(blocks)
    for _ in range(10):
        a, b = r0 * np.uint64(0xd2511f53), r1 * np.uint64(0xcd9e8d57)
        r0, l0, r1, l1 = (b >> 32) ^ l0 ^ k0, b & mask, (a >> 32) ^ l1 ^ k1, a & mask
        k0, k1 = (k0 + 0x9e3779b9) & mask, (k1 + 0xbb67ae85) & mask
    words = np.stack((r0, l0, r1, l1), axis=-1).reshape(-1)[:groups]
    rows = np.stack((words & 0xffff, words >> 16)).astype(np.int32) << 4
    return torch.from_numpy(rows).to(device)


def _tetra_rotated_chunk(groups, signs, noise):
    work = groups.float().reshape(-1, 16) * signs
    for span in (1, 2, 4, 8):
        left, right = work.reshape(-1, 2, span).unbind(1)
        work = torch.stack((left + right, left - right), 1).reshape(-1, 16)
    value, _, _ = tetra_chunk(work.reshape_as(groups) * .25, noise)
    return value.bfloat16()


def tetra_rotated_bf16(matrix, seed):
    """Produce TetraJet's BF16 backward GEMM operand with bounded FP32 scratch."""
    rows, cols = matrix.shape
    rotated_cols = (cols + 15) // 16 * 16
    padded_cols = (cols + 127) // 128 * 128
    values = []
    for lane in range(4):
        h = ((seed ^ (lane * 7919)) * 2654435761) & 0xffffffff
        bits = h ^ (h >> 16)
        values.extend(1. - 2. * ((bits >> j) & 1) for j in range(4))
    signs = matrix.new_tensor(values, dtype=torch.float32)
    result = matrix.new_empty((rows, rotated_cols), dtype=torch.bfloat16)
    step = max(1, 2**20 // padded_cols)
    op = chunk_operator(_tetra_rotated_chunk, matrix)
    for start in range(0, rows, step):
        block = matrix[start:start+step]
        if padded_cols != cols:
            block = torch.nn.functional.pad(block, (0, padded_cols - cols))
        groups = block.reshape(block.size(0), -1, 8, 16)
        noise = tetra_noise(groups, seed + start * padded_cols * 0x9e3779b1)
        result[start:start+step] = op(groups, signs, noise).flatten(1)[:, :rotated_cols]
    return result


def _shared_from_primary(weight, code, scale, global_scale, wide_global, effective_only, forward_only=False):
    micro = round_micro(scale / global_scale.clamp_min(1e-35))
    main, offset = fit_chunk(weight, code, micro * wide_global)
    return _shared_outputs(main, offset, wide_global, effective_only, forward_only)


def _shared_outputs(main, offset, wide_global, effective_only, forward_only):
    rows, width = main.shape
    main = main.bfloat16()
    residual = (offset.bfloat16() * 2).float().reshape(rows, -1, 16)
    tail_code, tail_scale = block_quantize(residual, wide_global, 1, True, None)
    tail = (levels(tail_code) * tail_scale).bfloat16().reshape(rows, width // 2)
    effective = None if forward_only else (
        main.float().reshape(rows, -1, 2) + .5 * tail.float().unsqueeze(-1)).reshape_as(main).bfloat16()
    return (None if effective_only else torch.cat((main, tail), dim=1)), effective


def _shared_chunk(weight, global_scale, wide_global, effective_only, forward_only=False):
    groups = weight.float().reshape(weight.size(0), -1, 16)
    code, scale = row_search(groups, global_scale, wide_global, 3, False)
    return _shared_from_primary(weight, code, scale, global_scale, wide_global, effective_only, forward_only)


def _planned_chunk(weight, plan, global_scale, refit_global, shared, effective_only, forward_only=False,
                   pairs=None, record_pairs=False):
    weight = weight.bfloat16()
    groups = weight.float().reshape(weight.size(0), -1, 16)
    if plan is None:
        code, scale, recorded = row_search(groups, global_scale, refit_global, 3, False, record=True)
    else:
        encoded = plan.int()
        micro = e4m3_value(encoded & 127)
        scale = micro * global_scale
        divisor = torch.where(encoded >= 128, scale, micro * refit_global)
        normalized = groups * divisor.clamp_min(1e-35).reciprocal()
        if not shared and qdq_mode(weight) != "reference":
            return (round_e2(normalized) * scale).reshape_as(weight).bfloat16(), None, None, None
        code = codes(normalized).to(torch.int8)
        recorded = None
    choices = None
    if shared and (record_pairs or pairs is not None):
        micro = round_micro(scale / global_scale.clamp_min(1e-35))
        if record_pairs:
            main, offset, choices = _fit_pairs(weight, code, micro * refit_global, True)
        else:
            main, offset = _replay_pairs(weight, code, micro * refit_global, pairs)
        primary, effective = _shared_outputs(main, offset, refit_global, effective_only, forward_only)
    elif shared:
        primary, effective = _shared_from_primary(weight, code, scale, global_scale, refit_global, effective_only, forward_only)
    else:
        primary = (levels(code) * scale).reshape_as(weight).bfloat16()
        effective = None
    return primary, effective, recorded, choices


def planned_projection(weight, peak, plan, shared, effective_only, forward_only=False, *, pairs=None, record_pairs=False):
    """Record or replay the winning scale for every group; the master is version-checked by the caller."""
    rows, width = weight.shape
    global_scale = peak / peak.new_tensor(2688.)
    refit_global = peak * (1. / 2688.)
    encoded = (weight.new_empty((rows, width // 16, 1), dtype=torch.uint8)
               if plan is None else None)
    packed_width = width + width // 2 if shared else width
    primary = None if shared and effective_only else weight.new_empty((rows, packed_width), dtype=torch.bfloat16)
    effective = torch.empty_like(weight, dtype=torch.bfloat16) if shared and not forward_only else None
    step = max(1, (2**19 if shared else 2**20) // width)
    op = chunk_operator(_planned_chunk, weight)
    for start in range(0, rows, step):
        block = slice(start, start + step)
        saved = None if pairs is None or record_pairs else pairs[block]
        part, rounded, new_codes, choices = op(weight[block], None if plan is None else plan[block],
                                               global_scale, refit_global, shared, effective_only, forward_only,
                                               saved, record_pairs)
        if record_pairs:
            pairs[block] = choices
        if primary is not None:
            primary[block] = part
        if effective is not None:
            effective[block] = rounded
        if encoded is not None:
            encoded[block] = new_codes
    return primary, effective, encoded


def shared_projection(weight, peak, effective_only, forward_only=False):
    """Write the packed GEMM and backward weights without full-size fit intermediates."""
    rows, width = weight.shape
    if width % 32:
        raise ValueError("Shared residual requires a contraction width divisible by 32")
    global_scale = peak / peak.new_tensor(2688.)
    wide_global = peak * (1. / 2688.)
    packed = None if effective_only else weight.new_empty((rows, width + width // 2), dtype=torch.bfloat16)
    effective = None if forward_only else torch.empty_like(weight, dtype=torch.bfloat16)
    op = chunk_operator(_shared_chunk, weight)
    step = max(1, 2**19 // width)
    for start in range(0, rows, step):
        block = slice(start, start + step)
        part, rounded = op(weight[block], global_scale, wide_global, effective_only, forward_only)
        if effective is not None:
            effective[block] = rounded
        if packed is not None:
            packed[block] = part
    return packed, effective


def _tile_weight_chunk(weight, global_scale, stored, cast_master=True):
    source = weight.bfloat16() if cast_master else weight
    blocks = source.float().reshape(weight.size(0) // 16, 16, weight.size(1) // 16, 16)
    if stored is None:
        peak = blocks.abs().amax(-1).amax(1)
        stored = e4m3_code(peak / (6 * global_scale.clamp_min(1e-35))).to(torch.uint8)
    scale = e4m3_value(stored)[:, None, :, None] * global_scale
    normalized = blocks * scale.clamp_min(1e-35).reciprocal()
    level = round_e2(normalized) if qdq_mode(weight) != "reference" else levels(codes(normalized))
    rounded = level * scale
    return rounded.reshape_as(weight).bfloat16(), stored


def tiled_weight(weight, global_scale, plan, *, record=True, cast_master=True):
    if qdq_mode(weight) == "triton" and weight.is_contiguous():
        from .fused_qdq import tiled_weight as fused
        return fused(weight, global_scale, plan, record, cast_master)
    rows, cols = weight.shape
    step = max(16, (2**20 // cols // 16) * 16)
    result = torch.empty_like(weight, dtype=torch.bfloat16)
    recorded = weight.new_empty((rows // 16, cols // 16), dtype=torch.uint8) if plan is None and record else None
    op = chunk_operator(_tile_weight_chunk, weight)
    for start in range(0, rows, step):
        block = slice(start, start + step)
        tiles = slice(start // 16, (start + step) // 16)
        value, micro = op(weight[block], global_scale, None if plan is None else plan[tiles], cast_master)
        result[block] = value
        if recorded is not None:
            recorded[tiles] = micro
    return result, recorded

def _mx_chunk(groups):
    scale = (groups.abs().amax(-1, keepdim=True) / 448).clamp_min(2.0 ** -126).log2().ceil().exp2()
    return (e4m3(groups / scale) * scale).bfloat16()


def tetra_mx_bf16(matrix):
    rows, cols = matrix.shape
    padded = (cols + 31) // 32 * 32
    step = max(1, 2**20 // padded)
    # NPU E4M3 decoding materializes contiguous codes. The CPU reference preserves strides.
    result = (torch.empty_like(matrix, dtype=torch.bfloat16) if matrix.device.type == "cpu" and padded == cols else
              matrix.new_empty((rows, cols), dtype=torch.bfloat16))
    op = chunk_operator(_mx_chunk, matrix)
    for start in range(0, rows, step):
        block = matrix[start:start+step].float()
        if padded != cols:
            block = torch.nn.functional.pad(block, (0, padded-cols))
        result[start:start+step] = op(block.reshape(-1, padded // 32, 32)).flatten(1)[:, :cols]
    return result
