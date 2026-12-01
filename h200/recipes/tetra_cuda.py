"""Hopper kernels for TetraJet's two-level scales, seeded rotation and OsciReset."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _lcg_noise(offset, seed):
    # The reference advances one LCG four times per consecutive four payloads.
    lane = offset % 4
    start = (seed.to(tl.uint32) + (offset & 0xfffffffc).to(tl.uint32) * 0x9e3779b1) * 747796405 + 2891336453
    first = start * 1664525 + 1013904223
    second = first * 1664525 + 1013904223
    third = second * 1664525 + 1013904223
    fourth = third * 1664525 + 1013904223
    bits = tl.where(lane == 0, first, tl.where(lane == 1, second, tl.where(lane == 2, third, fourth)))
    return (bits.to(tl.uint32) >> 9).to(tl.float32) * (2. ** -23) - .5


@triton.jit
def _max_with_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _payload(x, GROUPS: tl.constexpr):
    small_max = tl.reduce(tl.abs(x).reshape(GROUPS * 8, 16), 1, _max_with_nan)
    outer = tl.reduce(small_max.reshape(GROUPS, 8), 1, _max_with_nan) * (1. / 2688.)
    outer = tl.where(outer == 0., 1., outer)
    inner = tl.div_rn(small_max.reshape(GROUPS, 8), outer[:, None]) * (1. / 6.)
    inner = tl.minimum(tl.where(inner == 0., 2. ** -9, inner), 448., propagate_nan=tl.PropagateNan.ALL)
    inner = inner.to(tl.float8e4nv).to(tl.float32)
    scale = (outer[:, None] * inner).reshape(GROUPS * 8, 1)
    scaled = tl.div_rn(x.reshape(GROUPS * 8, 16), tl.where(scale == 0., 1., scale))
    return scaled.reshape(GROUPS * 128), tl.broadcast_to(scale, (GROUPS * 8, 16)).reshape(GROUPS * 128)


@triton.jit(do_not_specialize=["seed", "signs"])
def _quantize(X, Order, Y, Scales, Codes, Scores, n, out_cols, stride_r, stride_c,
              seed, signs, GROUPS: tl.constexpr, SELECT: tl.constexpr, ROTATE: tl.constexpr,
              RANDOM: tl.constexpr, MX: tl.constexpr, DETAIL: tl.constexpr,
              WEIGHT: tl.constexpr, SCORE: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, GROUPS * 128)
    col = tl.program_id(1) * (GROUPS * 128) + lane
    src_col = tl.load(Order + col, col < n, other=0) if SELECT else col
    original = tl.load(X + row.to(tl.int64) * stride_r + src_col * stride_c, col < n, other=0.).to(tl.float32)
    x = original.to(tl.bfloat16).to(tl.float32) if WEIGHT else original
    if ROTATE:
        neg = ((signs >> (lane % 16)) & 1) != 0
        x = tl.where(neg, -x, x)
        for bit in tl.static_range(4):
            peer = tl.gather(x, lane ^ (1 << bit), 0)
            x = tl.where((lane & (1 << bit)) == 0, x + peer, peer - x)
        x = x * .25
    dest = row.to(tl.int64) * out_cols + col
    if MX:
        groups = x.reshape(GROUPS * 4, 32)
        peak = tl.reduce(tl.abs(groups), 1, _max_with_nan) * (1. / 448.)
        exp = libdevice.ceil(libdevice.log2(tl.maximum(peak, 2. ** -126, propagate_nan=tl.PropagateNan.ALL)))
        scale = libdevice.exp2(exp)
        z = tl.div_rn(groups, scale[:, None])
        payload = tl.minimum(tl.maximum(z, -448., propagate_nan=tl.PropagateNan.ALL), 448.,
                             propagate_nan=tl.PropagateNan.ALL).to(tl.float8e4nv).to(tl.float32)
        y = (payload * scale[:, None]).reshape(GROUPS * 128)
    else:
        z, scale = _payload(x, GROUPS)
        a = tl.abs(z)
        if RANDOM:
            padded = tl.cdiv(n, 128) * 128
            noise = _lcg_noise(row.to(tl.uint32) * padded + col.to(tl.uint32), seed)
            a = tl.where(a <= 2., tl.minimum(2., tl.maximum(0., a + .5 * noise)),
                         tl.where(a <= 4., tl.minimum(4., tl.maximum(2., a + noise)),
                                  tl.minimum(6., tl.maximum(4., a + 2. * noise))))
        code = ((a > .25).to(tl.int32) + (a >= .75) + (a > 1.25) + (a >= 1.75)
                + (a > 2.5) + (a >= 3.5) + (a > 5.))
        # bucketize(NaN) gives upper=7, and both midpoint comparisons are false.
        code = tl.where(z != z, 6, code)
        level = tl.where(code <= 4, code.to(tl.float32) * .5,
                         tl.where(code == 5, 3., tl.where(code == 6, 4., 6.)))
        y = libdevice.copysign(level, z) * scale
        if DETAIL:
            tl.store(Scales + dest, scale, col < out_cols)
            tl.store(Codes + dest, code.to(tl.uint8), col < out_cols)
        if SCORE:
            width = tl.where(code <= 3, .5, tl.where(code == 4, .75, tl.where(code == 5, 1.,
                             tl.where(code == 6, 1.5, 2.))))
            score = tl.div_rn(tl.abs(original - y), tl.maximum(scale * width, 1.e-30))
            tl.store(Scores + dest, score, col < out_cols)
    tl.store(Y + dest, y, col < out_cols)


def quantize(matrix, seed=None, *, order=None, rotate=False, mx=False, detail=False,
             weight=False, score=False, dtype=torch.float32):
    order = order.contiguous() if order is not None else None
    n = matrix.shape[1] if order is None else order.numel()
    cols = triton.cdiv(n, 16) * 16 if rotate else n
    out = torch.empty((matrix.shape[0], cols), device=matrix.device, dtype=dtype)
    scales = torch.empty_like(out) if detail else out
    codes = torch.empty_like(out, dtype=torch.uint8) if detail else out
    scores = torch.empty_like(out) if score else out
    if matrix.stride(1) != 1 and order is None:
        # Read contiguous tiles instead of repeatedly striding across a large GEMM operand.
        matrix = matrix.contiguous()
    signs = 0
    if rotate:
        for i in range(4):
            bits = ((seed ^ (i * 7919)) * 2654435761) & 0xffffffff
            signs |= ((bits ^ (bits >> 16)) & 15) << (i * 4)
    if out.numel():
        with torch.cuda.device(matrix.device):
            _quantize[(matrix.size(0), triton.cdiv(cols, 512))](
                matrix, matrix if order is None else order, out, scales, codes, scores,
                n, cols, matrix.stride(0), matrix.stride(1), 0 if seed is None else seed, signs,
                GROUPS=4, SELECT=order is not None, ROTATE=rotate, RANDOM=seed is not None,
                MX=mx, DETAIL=detail, WEIGHT=weight, SCORE=score, enable_fp_fusion=False)
    if detail:
        return out, scales, codes
    return (out, scores) if score else out


@triton.jit
def _tracking(W, Q, Idx, Order, Prev, PrevQ, Path, PathQ, count, cols, sr, sc,
              SELECT: tl.constexpr, INIT: tl.constexpr, RESET: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = pos < count
    logical = tl.load(Idx + pos, valid, other=0)
    col = logical % cols
    src = tl.load(Order + col, valid, other=0) if SELECT else col
    addr = W + logical // cols * sr + src * sc
    q = tl.load(Q + logical, valid, other=0.)
    if RESET:
        path = tl.load(Path + pos, valid, other=0.)
        path_q = tl.load(PathQ + pos, valid, other=0.)
        tl.store(addr, q, valid & (path > 0.) & (path_q >= 8. * path))
    else:
        w = tl.load(addr, valid, other=0.).to(tl.float32)
        if INIT:
            path = tl.full((BLOCK,), 0, tl.float32)
            path_q = tl.full((BLOCK,), 0, tl.float32)
        else:
            path = tl.load(Path + pos, valid) + tl.abs(w - tl.load(Prev + pos, valid))
            path_q = tl.load(PathQ + pos, valid) + tl.abs(q - tl.load(PrevQ + pos, valid))
        tl.store(Path + pos, path, valid)
        tl.store(PathQ + pos, path_q, valid)
        tl.store(Prev + pos, w, valid)
        tl.store(PrevQ + pos, q, valid)


def track(layer, order, tick):
    weight = layer.weight
    order = order.contiguous() if order is not None else None
    initial = tick == 0
    if initial:
        q, scores = quantize(weight, order=order, weight=True, score=True)
        count = max(1, (scores.numel() + 9) // 10)
        layer.indices = scores.flatten().topk(count, sorted=False).indices
        for key in ("previous", "previous_q", "path", "path_q"):
            setattr(layer, key, torch.empty(count, device=weight.device, dtype=torch.float32))
    else:
        q = quantize(weight, order=order, weight=True)
    reset = tick > layer.reset_window
    with torch.cuda.device(weight.device):
        _tracking[(triton.cdiv(layer.indices.numel(), 256),)](
            weight, q, layer.indices, weight if order is None else order, layer.previous,
            layer.previous_q, layer.path, layer.path_q, layer.indices.numel(), q.size(1),
            *weight.stride(), SELECT=order is not None, INIT=initial, RESET=reset,
            BLOCK=256, enable_fp_fusion=False)
    if reset:
        # The reference's indexed assignment bumps Parameter._version even when
        # no candidate qualifies. Raw Triton stores bypass PyTorch's dispatcher.
        torch.autograd.graph.increment_version(weight)
        for key in layer.track_buffers:
            setattr(layer, key, getattr(layer, key).new_empty(0))
