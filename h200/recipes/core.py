"""Hopper reference for the NVFP4 training runs. GEMMs use decoded BF16 operands.

FP4 codes are signed magnitude indices in [-7, 7]; scale is the E4M3 block
value times the tensor-global FP32 scale. TE stochastic rounding uses the
per-rank PyTorch RNG; the MS-EDEN path uses the source run's private counter.

The MS-EDEN and swizzle/Philox behavior follows Quartet-II, copyright 2026
IST Austria (Erik Schultheis), Apache-2.0. This module is a PyTorch numerical
port; see QUARTET-LICENSE.txt and tests/fixtures/README.md for attribution.
"""
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from statistics import NormalDist
import math
import hashlib
import os
from weakref import ref

import torch
from torch.nn import functional as F

from ascend910b import ops as ascend


@lru_cache(maxsize=32)
def _levels(device):
    return torch.tensor((0, .5, 1, 1.5, 2, 3, 4, 6), device=device)


def _decode(c):
    if c.device.type == "npu":
        return ascend.levels(c)
    return _levels(c.device)[c.abs().long()] * c.sign()


def _codes(v, stochastic=False):
    """E2M1 round-to-nearest-even, or probability-proportional stochastic rounding."""
    if v.device.type == "npu":
        if not stochastic:
            return ascend.codes(v).to(torch.int8)
        a = v.abs()
        hi = 1 + (a > .5).int() + (a > 1.) + (a > 1.5) + (a > 2.) + (a > 3.) + (a > 4.)
        low = ascend.levels(hi - 1)
        prob = (a - low) / (ascend.levels(hi) - low)
        code = hi - 1 + (torch.rand_like(a) < prob)
        return torch.where(v < 0, -code, code).to(torch.int8)
    a = v.abs().contiguous()
    levels = _levels(v.device)
    if stochastic:
        hi = torch.searchsorted(levels, a).clamp_(1, 7)
        lo = hi - 1
        prob = (a - levels[lo]) / (levels[hi] - levels[lo])
        idx = lo + (torch.rand_like(a) < prob)
    else:
        # Ties at .25, 1.25, 2.5, 5 go down; the alternating ties go up.
        idx = ((a > .25).to(torch.int8) + (a >= .75) + (a > 1.25)
               + (a >= 1.75) + (a > 2.5) + (a >= 3.5) + (a > 5.))
    return torch.where(v < 0, -idx, idx).to(torch.int8)


def _fp8(v):
    if v.device.type == "npu":
        return ascend.round_micro(v)
    return v.clamp(0, 448).to(torch.float8_e4m3fn)


@dataclass
class Quantized:
    value: torch.Tensor | None
    codes: torch.Tensor | None
    scale: torch.Tensor | None          # [rows, ceil(cols / 16), 1] in decoded units
    global_scale: torch.Tensor


def _absolute_max(x):
    if (ascend.qdq_mode(x) == "triton" and 2**16 <= x.numel() < 2**31 and x.ndim == 2
            and x.dtype in (torch.bfloat16, torch.float32) and (x.is_contiguous() or x.T.is_contiguous())
            and not (torch.is_grad_enabled() and x.requires_grad)):
        from ascend910b.fused_qdq import absmax
        return absmax(x)
    from .acceleration import enabled
    if (x.is_cuda and x.numel() >= 16384 and x.dtype in (torch.bfloat16, torch.float32)
            and not (torch.is_grad_enabled() and x.requires_grad)
            and (x.is_contiguous() or x.T.is_contiguous()) and enabled(x)):
        from .forward_cuda import absmax
        return absmax(x)
    return x.abs().amax().float()


def quantize(x, *, tile=1, radius=0, protect_zero=False, global_scale=None,
             stochastic=False, four_six=False, amax=None, metadata=True, decode=True, reuse_bf16=False):
    """Row-16 (or weight tile 16x16) NVFP4 with optional scale search."""
    if x.ndim != 2 or tile not in (1, 16) or (radius and tile != 1):
        raise ValueError("Expected a matrix with 1x16 or 16x16 scale blocks")
    rows, cols = x.shape
    if not decode and not metadata:
        raise ValueError("Quantization must return decoded values or metadata")
    if amax is not None and global_scale is not None:
        raise ValueError("Supply amax for a slice of a parent tensor or an inherited tail scale, not both")
    inherited = global_scale is not None
    if global_scale is None:
        divisor = 6 * (256 if four_six else 448)
        amax = _absolute_max(x) if amax is None else amax.float()
        # Use a correctly rounded FP32 divide also on CUDA, where division by a
        # Python scalar can lower to multiplication by a rounded reciprocal.
        global_scale = (amax / amax.new_tensor(divisor) if x.device.type == "npu"
                        else (amax.double() / divisor).float())
    # A zero global scale is meaningful. Only guard division by zero.
    # Triton constant-folds /2688 in the fitter to a multiply; the baseline
    # producer forms the true divide. One ULP matters at E2M1 midpoints.
    refit_global = amax * (1./2688.) if radius and amax is not None else global_scale
    # Direct differentiable use remains in torch. The fused search supports
    # complete channel blocks; other shapes retain the padded reference path.
    from .acceleration import enabled
    stochastic_supported = tile == 1 and radius == 0 and not four_six
    if (rows and cols and cols % 16 == 0 and x.dtype in (torch.bfloat16, torch.float32)
            and radius in (0, 1, 3) and not (four_six and radius)
            and (not stochastic or stochastic_supported)
            and global_scale.shape == () and global_scale.dtype == torch.float32
            and global_scale.device == x.device
            and not (torch.is_grad_enabled() and (x.requires_grad or global_scale.requires_grad))
            and enabled(x)):
        from .cuda_quantize import quantize_blocks
        value, codes, scales = quantize_blocks(
            x, global_scale, refit_global, tile, radius, protect_zero, inherited, four_six, stochastic, metadata, decode)
        return Quantized(value, codes, scales, global_scale)
    qdq = ascend.qdq_mode(x)
    direct = (qdq != "reference" and not radius and not four_six and not metadata and decode
              and not (torch.is_grad_enabled() and (x.requires_grad or global_scale.requires_grad)))
    if (direct and tile == 16 and not stochastic and not inherited and not reuse_bf16
            and rows and cols and not (rows % 16 or cols % 16)):
        return Quantized(ascend.tiled_weight(x, global_scale, None, record=False, cast_master=False)[0], None, None, global_scale)
    safe_global = global_scale.clamp_min(1e-35)
    width = math.ceil(cols / 16) * 16
    if reuse_bf16:
        if x.dtype != torch.bfloat16 or not x.is_contiguous() or x.requires_grad or metadata or not decode:
            raise ValueError("In-place decode requires a disposable contiguous BF16 operand")
        data = x
    else:
        data = torch.empty_like(x, dtype=torch.bfloat16) if decode else None
    if direct and qdq == "triton" and tile == 1 and not stochastic and rows and cols == width and x.is_contiguous():
        from ascend910b.fused_qdq import row_values
        row_values(x, global_scale, inherited, None, out=data)
        return Quantized(data, None, None, global_scale)
    code_store = torch.empty_like(x, dtype=torch.int8) if metadata else None
    scale_store = x.new_empty((rows, width // 16, 1), dtype=torch.float32) if metadata else None
    # Bound FP32 search temporaries for 7B projections. Keep one candidate live.
    step = max(16, (2**20 // width // 16) * 16)
    for start in range(0, rows, step):
        block = x[start:start + step]
        n = block.shape[0]
        raw = block if width == cols and n % tile == 0 else F.pad(block, (0, width-cols, 0, (-n) % tile))
        if direct and tile == 1 and (not stochastic or raw.is_contiguous()):
            group = raw.reshape(n, width // 16, 16)
            noise = torch.rand_like(group, dtype=torch.float32, memory_format=torch.contiguous_format) if stochastic else None
            if qdq == "triton" and raw.is_contiguous():
                from ascend910b.fused_qdq import row_values
                if cols == width and data.is_contiguous():
                    row_values(raw, global_scale, inherited, noise, out=data[start:start + n])
                    continue
                out = row_values(raw, global_scale, inherited, noise)
            else:
                out = ascend.row_values(group.float(), global_scale, inherited, noise)
            data[start:start + n] = out.reshape(n, width)[:, :cols]
            continue
        raw = raw.float()
        group = raw.reshape(-1, width // 16, 16)
        if x.device.type == "npu" and not four_six:
            if radius:
                code, scale = ascend.chunk_operator(ascend.row_search, x)(
                    group, global_scale, refit_global, radius, protect_zero)
            else:
                # Draw on the rank RNG outside the compiled graph to preserve replay.
                noise = torch.rand_like(group) if stochastic else None
                code, scale = ascend.chunk_operator(ascend.block_quantize, x)(
                    group, global_scale, tile, inherited, noise)
            dest = slice(start, start + n)
            if decode:
                data[dest] = (ascend.levels(code) * scale).reshape(-1, width)[:n, :cols]
            if metadata:
                code_store[dest] = code.reshape(-1, width)[:n, :cols]
                scale_store[dest] = scale[:n]
            continue
        peak = group.abs().amax(-1, keepdim=True)
        if tile == 16:
            peak = peak.reshape(-1, 16, width // 16, 1).amax(1, keepdim=True).expand(-1, 16, -1, -1).reshape_as(peak)
        base_fp8 = _fp8(peak / (6 * safe_global))
        scale = base_fp8.float() * global_scale
        if inherited:
            code = _codes(group / scale.clamp_min(1e-35), stochastic)
        else:
            code = _codes(group * scale.clamp_min(1e-35).reciprocal(), stochastic)
        if radius or four_six:
            target = torch.where(code != 0, group, 0.) if protect_zero else group
            best = (_decode(code) * scale - target).square().sum(-1, keepdim=True)
            offsets = (0,) if four_six else range(-radius, radius+1)
            for offset in offsets:
                if four_six:
                    alt = _fp8(peak / (4 * safe_global))
                elif offset != 0:
                    alt = (base_fp8.view(torch.uint8).to(torch.int16) + offset).clamp_(1, 126).to(torch.uint8).view(torch.float8_e4m3fn)
                else:
                    continue
                candidate_scale = alt.float() * global_scale
                candidate = _codes(target * (alt.float()*refit_global).clamp_min(1e-35).reciprocal())
                err = (_decode(candidate) * candidate_scale - target).square().sum(-1, keepdim=True)
                win = err < best
                code = torch.where(win, candidate, code)
                scale = torch.where(win, candidate_scale, scale)
                best = torch.minimum(best, err)
        dest = slice(start, start+n)
        if decode:
            data[dest] = (_decode(code) * scale).reshape(-1, width)[:n, :cols]
        if metadata:
            code_store[dest] = code.reshape(-1, width)[:n, :cols]
            scale_store[dest] = scale[:n]
    return Quantized(data, code_store, scale_store, global_scale)


def split_sar(x, rho=.003):
    flat = x.float()
    if rho == 0:
        return x, torch.zeros_like(x)
    std, mean = torch.std_mean(flat, unbiased=False)
    z = NormalDist().inv_cdf(1-rho/2)
    from .acceleration import enabled
    if (x.is_cuda and x.is_contiguous() and x.numel() and x.dtype in (torch.bfloat16, torch.float32)
            and not (torch.is_grad_enabled() and x.requires_grad) and enabled(x)):
        from .forward_cuda import split_outliers
        return split_outliers(x, std, mean, z)
    mask = ((flat-mean).abs() >= std * z) & (std > 0)
    return torch.where(mask, 0., x), torch.where(mask, x, 0.)


def shared_weights(w, primary, *, peak=None):
    """Joint adjacent-code search, followed by inherited-scale FP4 coding of 2b."""
    rows, cols = w.shape
    if cols % 32:
        raise ValueError("Shared residual requires a contraction width divisible by 32")
    from .acceleration import enabled
    if (not (torch.is_grad_enabled() and (w.requires_grad or primary.scale.requires_grad
                                        or primary.global_scale.requires_grad)) and enabled(w)):
        from .pair_fit import fit_pairs
        return fit_pairs(w, primary)
    main = torch.empty_like(w, dtype=torch.bfloat16)
    offsets = torch.empty((rows, cols//2), device=w.device, dtype=torch.bfloat16)
    step = max(1, 2**19 // cols)
    # The wide kernel recomputes the global factor as a multiply by the
    # rounded reciprocal when fitting pairs and packing their half-width tail.
    wide_global = (_absolute_max(w) if peak is None else peak) * (1. / 2688.)
    for start in range(0, rows, step):
        s = slice(start, start + step)
        micro = _fp8(primary.scale[s] / primary.global_scale.clamp_min(1e-35))
        if w.device.type == "npu":
            main[s], offsets[s] = ascend.chunk_operator(ascend.fit_chunk, w)(
                w[s], primary.codes[s], micro.float() * wide_global)
            continue
        scale = (micro.float() * wide_global).expand(-1, -1, 8)
        left, right = w[s].float().reshape(-1, cols//16, 8, 2).unbind(-1)
        lcode, rcode = primary.codes[s].reshape(-1, cols//16, 8, 2).unbind(-1)
        # The native kernel fuses subtraction with its product. addcmul can
        # lower to two roundings on CUDA. FP64 exactly represents the product
        # of an E2M1 code and an FP32 scale; cast once after subtraction.
        l64,r64,scale64 = left.double(),right.double(),scale.double()
        best = torch.full_like(left, torch.inf)
        chosen_l, chosen_r, chosen_b = left, right, left
        for dl in (0,-1,1):
            left_level = _decode((lcode+dl).clamp(-7,7))
            ql = left_level * scale
            el = (l64-left_level.double()*scale64).float()
            for dr in (0,-1,1):
                right_level = _decode((rcode+dr).clamp(-7,7))
                qr = right_level * scale
                er = (r64-right_level.double()*scale64).float()
                b = .5*(el+er)
                cost = .25*(el-er).square() + .025*b.square()
                win = cost < best
                chosen_l = torch.where(win, ql, chosen_l)
                chosen_r = torch.where(win, qr, chosen_r)
                chosen_b = torch.where(win, b, chosen_b)
                best = torch.minimum(best, cost)
        main[s] = torch.stack((chosen_l, chosen_r), -1).reshape(-1, cols)
        offsets[s] = chosen_b.reshape(-1, cols//2)
    correction = quantize(offsets*2, global_scale=wide_global, metadata=False).value
    effective = (main.float().unflatten(-1, (-1, 2)) + .5 * correction.float().unsqueeze(-1)).flatten(-2).bfloat16()
    return main, correction, effective


@lru_cache(maxsize=32)
def _hadamard_transpose(size, device):
    h = torch.ones((1,1), dtype=torch.float32, device=device)
    while h.size(0) < size:
        positive = torch.cat((h, h), dim=-1)
        negative = torch.cat((h, -h), dim=-1)
        h = torch.cat((positive, negative), 0)
    if size == 128:
        # RHT128's packed fragment permutation, as in quartet2.rht.swizzle_hadamard.
        order = [base + 4*tile + j for base in (0,64) for tile in range(4)
                 for j in (0,1,2,3,16,17,18,19,32,33,34,35,48,49,50,51)]
        h = h[order]
    return (h/math.sqrt(size)).bfloat16().T.contiguous()


def _rotate(x, signs):
    size = signs.numel()
    pad = (-x.shape[-1]) % size
    padded = F.pad(x, (0, pad)) if pad else x
    ht = _hadamard_transpose(size, x.device)
    # The native RHT kernel keeps FP32 products before EDEN quantization.
    # BF16-rounded Hadamard entries and BF16 inputs are exactly representable.
    with torch.autocast(device_type=x.device.type, enabled=False):
        signed = (padded.reshape(-1,size) * signs.to(torch.bfloat16)).bfloat16()
        if x.is_cuda:
            return torch.mm(signed, ht, out_dtype=torch.float32).reshape_as(padded)
        return (signed.float() @ ht.float()).reshape_as(padded)


def _signed_rotation(signs):
    # Multiplication by +/-1 is exact in BF16. Fold the signs into the small
    # basis once per projection instead of streaming every large operand twice.
    ht = _hadamard_transpose(signs.numel(), signs.device)
    return ht * signs.to(torch.bfloat16)[:, None]


def _apply_rotation(x, matrix, output_dtype=torch.float32):
    size = matrix.shape[0]
    if x.is_cuda and x.ndim == 2 and x.stride(0) == 1:
        from .acceleration import enabled
        if enabled(x):
            from .rotation_cuda import supported, rotate
            if supported(x, size):
                return rotate(x, matrix, output_dtype)
    pad = (-x.shape[-1]) % size
    if pad:
        x = F.pad(x, (0, pad))
    with torch.autocast(device_type=x.device.type, enabled=False):
        if ascend.graph_enabled(x):
            order = ascend.hadamard_order(size, x.device)
            return ascend.chunk_operator(ascend.butterfly, x)(x, matrix[:, 0].contiguous(), order).to(output_dtype)
        blocks = x.reshape(-1, size).bfloat16()
        if x.is_cuda:
            rotated = torch.mm(blocks, matrix, out_dtype=output_dtype)
        else:
            rotated = torch.mm(blocks.float(), matrix.float()).to(output_dtype)
    return rotated.reshape(x.shape)


def _key(*parts):
    data = "/".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(),"little") & ((1<<63)-1)


def _philox4(seed, x, y):
    mask = 0xffffffff
    r0,l0,r1,l1 = x,y,0,0
    k0,k1 = seed & mask, (seed >> 32) & mask
    for _ in range(10):
        a = r0*0xd2511f53
        b = r1*0xcd9e8d57
        r0,l0,r1,l1 = (b>>32)^l0^k0, b&mask, (a>>32)^l1^k1, a&mask
        k0 = (k0+0x9e3779b9)&mask
        k1 = (k1+0xbb67ae85)&mask
    return r0,l0,r1,l1


def _scale_thresholds(seed, groups, device):
    # Each CUDA CTA handles 64 rows, 64 scales. All lanes at the same
    # threadIdx.x have the same counter, split its low/high words at row 32.
    rows = [[], []]
    for g in range(0, groups, 8):
        for s in (seed,seed+1):
            words = _philox4(s,(g//8)%8,g//64)
            rows[0].extend((v & 0xffff) << 4 for v in words)
            rows[1].extend((v >> 16) << 4 for v in words)
    return torch.tensor(rows, dtype=torch.int32,device=device)[:, :groups]


def _eden(x, seed):
    """Native group's preliminary FP32 scale (4 mantissa bits, RTZ) and MS-EDEN."""
    rows,width = x.shape
    from .acceleration import enabled
    if (x.is_cuda and x.dtype == torch.float32 and x.is_contiguous()
            and not (torch.is_grad_enabled() and x.requires_grad)
            and rows and width and width % 16 == 0 and x.numel() <= 2**31 - 1 and enabled(x)):
        from .eden_cuda import eden
        with torch.cuda.device(x.device):
            return eden(x, seed)
    codes = torch.empty_like(x,dtype=torch.int8)
    compact = ascend.step_optimized(x)
    scales = x.new_empty((rows,width//16,1), dtype=torch.bfloat16 if compact else torch.float32)
    step = max(1,2**20//width)
    for start in range(0,rows,step):
        block = slice(start,start+step)
        group = x[block].reshape(-1,width//16,16)
        if x.device.type == "npu" or compact:
            c, scales[block] = ascend.chunk_operator(ascend.eden_estimate, x)(group, compact)
            codes[block] = c.reshape(-1, width)
            continue
        initial = group.abs().amax(-1,keepdim=True)*(((17./16)*.93)/6.)
        base = (initial.view(torch.int32) & ~((1<<19)-1)).view(torch.float32)
        norm = group/base.clamp_min(1e-35)
        c = _codes(norm)
        dot = (norm*_decode(c)).sum(-1,keepdim=True)
        correction = torch.where(dot==0,1.,norm.square().sum(-1,keepdim=True)/dot.clamp_min(1e-35))
        scales[block] = (base*correction).bfloat16()
        codes[block] = c.reshape(-1,width)

    return _finish_eden(codes, scales, seed, step, compact)


def _finish_eden(codes, scales, seed, step, compact=False):
    rows, groups, _ = scales.shape
    width = groups * 16
    device = scales.device
    chunked = isinstance(codes, deque)
    direct_scale = ascend.backward_optimized(scales)
    tensor_scale = scales.amax().float()/256
    noise = (ascend.eden_thresholds(seed, groups, device) if groups >= 128 and ascend.accelerated(scales)
             else _scale_thresholds(seed, groups, device))
    rowsel = (torch.arange(rows,device=device)//32%2)
    out = (scales.new_empty((rows, width), dtype=torch.bfloat16) if chunked
           else torch.empty_like(codes, dtype=torch.bfloat16))
    for start in range(0,rows,step):
        block = slice(start,start+step)
        if device.type == "npu" or compact:
            coded = codes.popleft() if chunked else codes[block].reshape(-1, groups, 16)
            out[block] = ascend.chunk_operator(ascend.eden_decode, scales)(
                coded, scales[block], tensor_scale,
                noise[rowsel[block]].unsqueeze(-1), compact, direct_scale).reshape(-1, width)
            continue
        target = scales[block]/tensor_scale.clamp_min(1e-35)
        bits = target.view(torch.int32)
        mantissa_mask = (1<<20)-1
        round_up = (bits&mantissa_mask) > noise[rowsel[block]].unsqueeze(-1)
        stochastic = torch.where(round_up,bits|mantissa_mask,bits&~mantissa_mask).view(torch.float32)
        micro = _fp8(torch.where((target>=.015625)&(target<=448),stochastic,target))
        coded = codes[block].reshape(-1,width//16,16)
        out[block] = (_decode(coded)*(micro.float()*tensor_scale)).reshape(-1,width)
    return out


def _rotated_eden(x, matrix, seed):
    if ascend.graph_enabled(x) or (x.numel() > 2**20 and ascend.replay_optimized(x)):
        size = matrix.size(0)
        rows, cols = x.shape
        width = math.ceil(cols / size) * size
        # The estimator already produced contiguous int8 groups. Keep those slabs
        # for decoding instead of copying an entire rotated operand a second time.
        keep_slabs = ascend.backward_optimized(x)
        codes = deque() if keep_slabs else x.new_empty((rows, width), dtype=torch.int8)
        compact = ascend.step_optimized(x)
        scales = x.new_empty((rows, width // 16, 1), dtype=torch.bfloat16 if compact else torch.float32)
        order = ascend.hadamard_order(size, x.device)
        first = matrix[:, 0].contiguous()
        op = ascend.chunk_operator(ascend.rotated_estimate, x)
        step = max(1, 2**20 // width)
        for start in range(0, rows, step):
            block = slice(start, start + step)
            values = x[block] if width == cols else F.pad(x[block], (0, width-cols))
            if ascend.graph_enabled(x):
                c, scales[block] = op(values, first, order, compact)
            else:
                # Keep eager matmul and its reduction order. Only the row range changes.
                rotated = _apply_rotation(values, matrix)
                c, scales[block] = ascend.eden_estimate(rotated.reshape(values.size(0), -1, 16), compact)
                del rotated
            if keep_slabs:
                codes.append(c)
            else:
                codes[block] = c.flatten(1)
        return _finish_eden(codes, scales, seed, step, compact)
    if x.is_cuda:
        from .rotation_cuda import supported, rotate
        if supported(x, matrix.shape[0]):
            return rotate(x, matrix, eden_seed=seed)
    return _eden(_apply_rotation(x, matrix), seed)


def _qii_product(a, b, signs, seeda, seedb, matrix=None):
    if matrix is None:
        ar = _eden(_rotate(a, signs), seeda)
        br = _eden(_rotate(b, signs), seedb)
    else:
        ar = _rotated_eden(a, matrix, seeda)
        br = _rotated_eden(b, matrix, seedb)
    return ar @ br.T


_rounding_counter = 0


def set_rounding_counter(completed_projection_backwards):
    """Restore source-style private RNG position when resuming a training run."""
    global _rounding_counter
    _rounding_counter = int(completed_projection_backwards)


def _next_quartet_seed():
    global _rounding_counter
    _rounding_counter += 1
    return _key(42,10000,int(os.environ.get('RANK',0)),_rounding_counter)


@lru_cache(maxsize=32)
def _te_signs(device):
    return torch.tensor([1,1,1,-1,1,-1,-1,-1,-1,-1,-1,1,-1,1,-1,-1], device=device)


@lru_cache(maxsize=32)
def _te_rotation(device):
    return _signed_rotation(_te_signs(device))


def _cached_tile_weight(weight, master, cache):
    if (cache is None or weight.numel() < 2**22 or any(n % 16 for n in weight.shape)
            or not ascend.replay_optimized(weight)):
        return None
    key = "nvfp4_16x16_scales"
    saved = cache.get(weight, key)
    if saved is None:
        if not cache.fits(weight, weight.numel() // 256 + 4):
            return None
        peak = _absolute_max(master)
        scale = peak / peak.new_tensor(2688.)
        value, plan = ascend.tiled_weight(master, scale, None)
        cache.put(weight, key, (scale, plan))
        return value
    return ascend.tiled_weight(master, *saved)[0]


def _te_rotated_operand(x, matrix, stochastic):
    if (ascend.qdq_mode(x) == "triton" and os.environ.get("ASCEND_TE_RHT", "mm") == "butterfly"
            and 2**24 < x.numel() < 2**31 and x.dtype == torch.bfloat16 and x.T.is_contiguous()
            and x.size(1) % 16 == 0):
        from ascend910b.fused_qdq import absmax, rotate_transpose
        rotated = rotate_transpose(x, matrix)
        return quantize(rotated, stochastic=stochastic, metadata=False, amax=absmax(rotated), reuse_bf16=True).value
    rotated = _apply_rotation(x, matrix, torch.bfloat16)
    # The rotation result is private to dW. Each quantization slab can overwrite
    # its input after computing codes, preserving the original global scale and RNG.
    reuse = x.numel() > 2**24 and rotated.is_contiguous() and ascend.backward_optimized(x)
    return quantize(rotated, stochastic=stochastic, metadata=False, reuse_bf16=reuse).value


def _te_dgrad(gq, w, weight_t):
    # Keep the temporary master and decoded weight out of the wgrad lifetime.
    if weight_t is None:
        if ascend.accelerated(w):
            # Max and deterministic element rounding in square tiles commute with transpose.
            from .weight_cache import active_weight_cache
            cache = active_weight_cache()
            stored = cache.get(w, "nvfp4_16x16_scales") if cache is not None and ascend.step_optimized(w) else None
            if stored is not None:
                projection = ascend.tiled_weight(w, *stored)[0]
            else:
                master = w.bfloat16()
                projection = _cached_tile_weight(w, master, cache)
            if projection is None:
                projection = quantize(master, tile=16, metadata=False).value
            weight_t = projection.T
        else:
            weight_t = quantize(w.bfloat16().T, tile=16, metadata=False).value
    return gq @ weight_t.T


def te_backward(g, x, w, *, weight_t=None):
    """TE default: two-dimensional weights, rowwise SR dY, RHT16 on wgrad."""
    g = g.reshape(-1, g.shape[-1]).bfloat16()
    x = x.reshape(-1, x.shape[-1]).bfloat16()
    gq = quantize(g, stochastic=True, metadata=False).value
    dx = _te_dgrad(gq, w, weight_t)
    del gq, weight_t
    from .acceleration import enabled
    if enabled(g) or ascend.accelerated(g):
        matrix = _te_rotation(g.device)
        gt = _te_rotated_operand(g.T, matrix, True)
        xt = _te_rotated_operand(x.T, matrix, False)
    else:
        signs = _te_signs(x.device)
        gt = quantize(_rotate(g.T, signs).bfloat16(), stochastic=True, metadata=False).value
        xt = quantize(_rotate(x.T, signs).bfloat16(), metadata=False).value
    return dx, gt @ xt.T


# (weight tile height, number of neighboring weight scales, activation scales)
# The source's early continuation uses mask-corrected gradients; the later
# throughput sweep uses full raw X for wgrad without mask corrections.
_ABLATION = {
    f"sar_qii_{stage}_{backward}": (tile, wr, xr)
    for stage, tile, wr, xr in (
        ("2d", 16, 0, 0), ("row16", 1, 0, 0),
        ("wscale", 1, 3, 0), ("joint", 1, 3, 1),
    )
    for backward in ("corrected", "full")
}


def _projection_weights(weight, recipe, tile, radius, use_packed, needs_master, replay_only):
    from .weight_cache import active_weight_cache, defers_backward_weights
    cache = active_weight_cache()
    if cache is not None:
        cached = cache.get(weight, recipe)
        if cached is not None:
            return cached
    shared = recipe == "shared_residual"
    # A byte per row-16 group can cover all 7B projections within the normal step cache.
    use_plan = (radius == 3 and tile == 1 and weight.shape[1] % 32 == 0 and cache is not None
                and weight.numel() >= 2**22 and ascend.replay_optimized(weight))
    plan_key = ("row16_scale", radius)
    retained = cache.get(weight, plan_key) if use_plan else None
    use_plan = use_plan and (retained is not None or cache.fits(weight, weight.numel() // 16 + 4))
    stream_master = (retained is not None and replay_only and recipe in ("shared_residual", "strong_no_residual")
                     and ascend.step_optimized(weight))
    master = weight if stream_master else weight.bfloat16()
    peak = retained[0] if retained is not None else (_absolute_max(master) if shared or use_plan else None)
    # Checkpoint will discard the saved value. Keep full operands only if the step cache can reuse them.
    forward_only = (recipe in ("shared_residual", "dense_residual") and defers_backward_weights()
                    and (use_plan or cache is None or not cache.fits(weight, weight.numel() * (7 if shared else 8))))
    tail = effective = None
    tile_weight = _cached_tile_weight(weight, master, cache) if tile == 16 and not radius else None
    if tile_weight is not None:
        projection = tile_weight
    elif use_plan:
        pair_cache = cache.pairs if shared else None
        entry = pair_cache.get(weight, recipe) if pair_cache is not None else None
        size = weight.numel() // 4
        if shared and entry is None and (pair_cache is None or not pair_cache.fits(weight, size)):
            pair_cache = cache.host_pairs
            entry = pair_cache.get(weight, recipe) if pair_cache is not None else None
        record_pairs = entry is None and pair_cache is not None and pair_cache.fits(weight, size)
        pairs = entry[0] if entry is not None else None
        if record_pairs:
            pairs = weight.new_empty((weight.size(0), weight.size(1) // 4), dtype=torch.uint8)
        projection, effective, encoded = ascend.planned_projection(
            master, peak, None if retained is None else retained[1], shared, replay_only, forward_only,
            pairs=pairs, record_pairs=record_pairs)
        if record_pairs:
            pair_cache.put(weight, recipe, (pairs,))
        if encoded is not None:
            cache.put(weight, plan_key, (peak, encoded))
    elif shared and ascend.accelerated(weight):
        projection, effective = ascend.shared_projection(master, peak, replay_only, forward_only)
    else:
        quantized = quantize(master, tile=tile, radius=radius, amax=peak, metadata=shared, decode=not shared)
        projection = quantized.value
        if shared and use_packed:
            from .pair_fit import fit_pairs
            if replay_only:
                effective = fit_pairs(master, quantized, peak=peak, effective_only=True)
            else:
                projection, effective = fit_pairs(master, quantized, packed=True, peak=peak)
        elif shared:
            main, short, effective = shared_weights(master, quantized, peak=peak)
            projection = torch.cat((main, short), 1)
    if recipe == "dense_residual":
        if ascend.accelerated(weight):
            tail = quantize(master - projection, metadata=False).value
            effective = None if forward_only else projection + tail
        else:
            tail = quantize((master.float() - projection.float()).bfloat16(), metadata=False).value
            effective = (projection.float() + tail.float()).bfloat16()
    if forward_only:
        # Non-reentrant checkpoint records shape/dtype/device here and materializes the actual value on replay.
        effective = master.new_empty(()).expand_as(master)
    weight_t = None
    if recipe in ("nvfp4", "sar") and cache is not None and not ascend.accelerated(weight):
        # The weights also use 16x16 scales on the transposed contraction.
        # This quantization is deterministic and independent of dY's SR.
        bytes_per_element = 4 if recipe == "nvfp4" else 6
        if cache.fits(weight, weight.numel() * bytes_per_element):
            weight_t = quantize(master.T, tile=16, metadata=False).value
    result = projection, tail, effective, master if needs_master and not stream_master else None, weight_t
    if cache is not None and not replay_only and not use_plan and not forward_only:
        # Leave space for the compact tile scales of later 7B blocks.
        if tile_weight is None or cache.fits(weight, (2 + 2 * needs_master) * weight.numel() + 32 * 2**20):
            cache.put(weight, recipe, result)
    return result


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, recipe, terminal_replay, replayed_output):
        omit_output = terminal_replay or replayed_output is not None
        xf = x.reshape(-1, x.shape[-1]).bfloat16()
        shape = (*x.shape[:-1], weight.size(0))
        sar = recipe in _ABLATION or recipe in ('sar','strong_no_residual','shared_residual','dense_residual')
        strong = recipe in _ABLATION or recipe in ('strong_no_residual','shared_residual','dense_residual')
        quartet = recipe == 'quartet_ii'
        te = recipe in ('nvfp4', 'sar')
        corrected = recipe.endswith('_corrected')
        ctx.recipe = recipe
        ctx.input_shape = x.shape
        ctx.input_dtype = x.dtype
        ctx.weight_dtype = weight.dtype
        ctx.forward_weight_ref = None
        if omit_output and te:
            ctx.save_for_backward(xf, weight)
            ctx.weight_t = None
            return xf.new_zeros(()).expand(shape) if terminal_replay else replayed_output

        tile, wr, xr = _ABLATION.get(recipe, (1 if strong or quartet else 16,
                                               3 if strong else 0, 1 if strong else 0))
        shared = recipe == "shared_residual"
        from .acceleration import enabled
        pack = shared and xf.size(1) % 32 == 0 and enabled(weight)
        projection, tail, effective, master, weight_t = _projection_weights(
            weight, recipe, tile, wr, pack, needs_master=sar, replay_only=omit_output)
        if not omit_output or quartet or corrected:
            dense, protected = split_sar(xf) if sar else (xf, None)
            qx = quantize(dense, radius=xr, protect_zero=bool(xr), metadata=False)
        # Strong recipes use original full X for dW; standalone Quartet requantizes Xq.
        rounded = projection if effective is None else effective
        if corrected:
            ctx.save_for_backward(qx.value, rounded, protected, master)
        elif te:
            ctx.save_for_backward(xf, weight)
            ctx.weight_t = ref(weight_t) if weight_t is not None else None
            if ascend.accelerated(weight):
                ctx.forward_weight_ref = ref(projection)
        else:
            ctx.save_for_backward(qx.value if quartet else xf, rounded)
        if omit_output:
            return xf.new_zeros(()).expand(shape) if terminal_replay else replayed_output

        inputs = qx.value
        if shared:
            if pack and inputs.is_contiguous():
                from .forward_cuda import pack_activation
                inputs = pack_activation(inputs, qx.global_scale)
            else:
                pair_mean = .5 * (inputs[:, ::2].float() + inputs[:, 1::2].float())
                xtail = quantize(pair_mean, global_scale=qx.global_scale, metadata=False).value
                inputs = torch.cat((inputs, xtail), 1)
        y = inputs @ projection.T
        if tail is not None:
            y = torch.addmm(y, inputs, tail.T)
        if protected is not None:
            y = torch.addmm(y, protected, master.T)
        return y.reshape(shape)

    @staticmethod
    def backward(ctx, grad):
        x,w,*aux = ctx.saved_tensors
        g = grad.reshape(-1,grad.shape[-1]).bfloat16()
        if ctx.recipe in ('nvfp4','sar'):
            weight_t = None if ctx.weight_t is None else ctx.weight_t()
            if ctx.forward_weight_ref is not None:
                projection = ctx.forward_weight_ref()
                if projection is not None:
                    weight_t = projection.T
            dx,dw = te_backward(g,x,w, weight_t=weight_t)
        else:
            seed = _next_quartet_seed()
            rng = torch.Generator(device='cpu').manual_seed(seed)
            signs = (torch.randint(0,2,(128,),generator=rng)*2-1).to(x.device, non_blocking=True)
            from .acceleration import enabled
            matrix = _signed_rotation(signs) if enabled(g) or ascend.accelerated(g) else None
            dx = _qii_product(g, w.T, signs, _key(seed,'g'), _key(seed,'w'), matrix)
            dw = _qii_product(g.T, x.T, signs, _key(seed,'gt'), _key(seed,'xt'), matrix)
            if aux:
                protected, master = aux
                dx = torch.where(protected != 0, g @ master, dx)
                dw = torch.addmm(dw, g.T, protected)
        return dx.reshape(ctx.input_shape).to(ctx.input_dtype), dw.to(ctx.weight_dtype), None, None, None


def linear(x, weight, bias, recipe, role):
    if recipe == 'bf16':
        return F.linear(x.bfloat16(),weight.bfloat16(),None if bias is None else bias.bfloat16())
    if recipe not in _ABLATION and recipe not in ('nvfp4','sar','quartet_ii','strong_no_residual','shared_residual','dense_residual'):
        raise ValueError(f"Unsupported H200 projection recipe {recipe!r}")
    from .weight_cache import capture_checkpoint_output, replays_terminal_projection, take_checkpoint_output
    replayed = take_checkpoint_output(role) if role in ("fc1", "qkv") else None
    out = _Linear.apply(x, weight, recipe, replays_terminal_projection(role), replayed)
    if role in ("fc1", "qkv") and replayed is None:
        capture_checkpoint_output(role, out)
    return out if bias is None else out+bias.to(out.dtype)
