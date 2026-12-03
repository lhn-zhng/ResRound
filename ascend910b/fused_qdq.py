"""Value-only NVFP4 QDQ for aligned Ascend matrices. Imported only in triton mode."""
import torch
try:
    import triton
    import triton.language as tl
except ImportError as exc:
    raise ImportError("Triton mode requires Triton-Ascend. Use the offline image or ASCEND_QDQ=direct.") from exc


@triton.jit
def _e4_code(x):
    x = tl.minimum(tl.maximum(x, 0.), 448.)
    bits = x.to(tl.int32, bitcast=True)
    normal = ((bits + 0x7ffff + ((bits >> 20) & 1)) >> 20) - 960
    sub = x * 512.
    lo = sub.to(tl.int32)
    frac = sub - lo
    sub_code = lo + ((frac > .5) | ((frac == .5) & ((lo & 1) != 0))).to(tl.int32)
    return tl.where(x < .015625, sub_code, normal)


@triton.jit
def _e4_value(code):
    normal = ((code.to(tl.int32) + 960) << 20).to(tl.float32, bitcast=True)
    return tl.where(code < 8, code.to(tl.float32) * .001953125, normal)


@triton.jit
def _decode_kernel(X, Y, N: tl.constexpr, B: tl.constexpr):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    code = tl.load(X + idx, idx < N, 0).to(tl.int32)
    tl.store(Y + idx, _e4_value(code), idx < N)


def decode(code):
    result = torch.empty_like(code, dtype=torch.float32)
    _decode_kernel[(triton.cdiv(code.numel(), 2048),)](code, result, code.numel(), 2048)
    return result


@triton.jit
def _levels(x):
    a = tl.abs(x)
    level = tl.where(a > 5., 6., tl.where(a >= 3.5, 4., tl.where(a > 2.5, 3.,
            tl.where(a >= 1.75, 2., tl.where(a > 1.25, 1.5, tl.where(a >= .75, 1.,
            tl.where(a > .25, .5, 0.)))))))
    return tl.where((x < 0.) & (level != 0.), -level, level)


@triton.jit
def _tile_kernel(X, G, Plan, Y, WIDTH: tl.constexpr, C: tl.constexpr,
                 REPLAY: tl.constexpr, RECORD: tl.constexpr, CAST_MASTER: tl.constexpr):
    pid = tl.program_id(0)
    stripes = tl.cdiv(WIDTH, C)
    row = (pid // stripes) * 16 + tl.arange(0, 16)
    col = (pid % stripes) * C + tl.arange(0, C)
    offs = row[:, None] * WIDTH + col[None, :]
    x = tl.load(X + offs, col[None, :] < WIDTH, 0.)
    if CAST_MASTER:
        x = x.to(tl.bfloat16)
    x = tl.reshape(x.to(tl.float32), (16, C // 16, 16))
    glob = tl.load(G)
    tile_col = (pid % stripes) * (C // 16) + tl.arange(0, C // 16)
    tile_idx = (pid // stripes) * (WIDTH // 16) + tile_col
    if REPLAY:
        code = tl.load(Plan + tile_idx, tile_col < WIDTH // 16, 0).to(tl.int32)
    else:
        peak = tl.max(tl.max(tl.abs(x), 2), 0)
        code = _e4_code(tl.div_rn(peak, 6. * tl.maximum(glob, 1.e-35)))
        if RECORD:
            tl.store(Plan + tile_idx, code, tile_col < WIDTH // 16)
    scale = _e4_value(code) * glob
    inv = tl.div_rn(1., tl.maximum(scale, 1.e-35))
    val = _levels(x * inv[None, :, None]) * scale[None, :, None]
    tl.store(Y + offs, tl.reshape(val, (16, C)), col[None, :] < WIDTH)


@triton.jit
def _row_kernel(X, G, Noise, Y, N: tl.constexpr, B: tl.constexpr,
                INHERITED: tl.constexpr, STOCHASTIC: tl.constexpr):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    data = tl.load(X + idx, idx < N, 0.).to(tl.float32)
    group = tl.reshape(data, (B // 16, 16))
    glob = tl.load(G)
    peak = tl.max(tl.abs(group), 1)
    code = _e4_code(tl.div_rn(peak, 6. * tl.maximum(glob, 1.e-35)))
    scale = _e4_value(code) * glob
    divisor = tl.maximum(scale, 1.e-35)
    if INHERITED:
        x = tl.div_rn(group, divisor[:, None])
    else:
        x = group * tl.div_rn(1., divisor)[:, None]
    if STOCHASTIC:
        noise = tl.reshape(tl.load(Noise + idx, idx < N, 0.), (B // 16, 16))
        a = tl.abs(x)
        gap = tl.where(a < 2., .5, tl.where(a < 4., 1., 2.))
        u = tl.minimum(a, 6.) / gap
        lo = tl.floor(u)
        mag = (lo + (noise < u - lo).to(tl.float32)) * gap
        level = tl.where((x < 0.) & (mag != 0.), -mag, mag)
    else:
        level = _levels(x)
    tl.store(Y + idx, tl.reshape(level * scale[:, None], (B,)), idx < N)


def tiled_weight(weight, scale, plan, record, cast_master):
    rows, cols = weight.shape
    result = torch.empty_like(weight, dtype=torch.bfloat16)
    saved = weight.new_empty((rows // 16, cols // 16), dtype=torch.uint8) if record and plan is None else None
    target = plan if plan is not None else saved
    grid = (rows // 16 * triton.cdiv(cols, 128),)
    _tile_kernel[grid](weight, scale, target if target is not None else result, result, cols, 128,
                       plan is not None, saved is not None, cast_master)
    return result, saved


def row_values(raw, scale, inherited, noise, *, out=None):
    result = torch.empty_like(raw, dtype=torch.bfloat16) if out is None else out
    _row_kernel[(triton.cdiv(raw.numel(), 1024),)](raw, scale, noise if noise is not None else result,
                                                   result, raw.numel(), 1024, inherited, noise is not None)
    return result


@triton.jit
def _rht16_kernel(X, Signs, Y, Repair, CHANNELS: tl.constexpr, TOKENS: tl.constexpr,
                  C: tl.constexpr):
    pid = tl.program_id(0)
    group = pid // tl.cdiv(CHANNELS, C)
    col = pid % tl.cdiv(CHANNELS, C) * C + tl.arange(0, C)
    lane = tl.arange(0, 16)
    src = (group * 16 + lane[None, :]) * CHANNELS + col[:, None]
    x = tl.load(X + src, col[:, None] < CHANNELS, 0.).to(tl.float32)
    bits = x.to(tl.int32, bitcast=True) & 0x7fffffff
    exp = bits >> 23
    hi = tl.max(exp, 1)
    lo = tl.min(tl.where(bits == 0, 255, exp), 1)
    # 8 significant bits in BF16 + 12 bits of exponent spread + 4 bits
    # for 16 summands fit in FP32. Exclude the overflow/underflow fringes.
    unsafe = (hi - lo > 12) | (lo < 8) | (hi > 248)
    dest_group = col * (TOKENS // 16) + group
    tl.store(Repair + dest_group, unsafe, col < CHANNELS)
    v = x * tl.load(Signs + lane)[None, :].to(tl.float32)
    for k in tl.static_range(4):
        span = 1 << k
        partner = tl.gather(v, tl.broadcast_to((lane ^ span)[None, :], (C, 16)), 1)
        v = tl.where((lane & span)[None, :] == 0, v + partner, partner - v)
    tl.store(Y + dest_group[:, None] * 16 + lane[None, :], v, col[:, None] < CHANNELS)


@triton.jit
def _absmax_kernel(X, Peaks, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    values = tl.load(X + i, i < N, 0).to(tl.float32)
    # Match torch.amax's propagation of NaNs.
    peak = tl.max(tl.abs(values), 0)
    peak = tl.where(tl.max((values != values).to(tl.int32), 0) > 0, float("nan"), peak)
    tl.store(Peaks + tl.program_id(0), peak)


def absmax(x):
    n = x.numel()
    parts = torch.empty(triton.cdiv(n, 2048), device=x.device, dtype=torch.float32)
    _absmax_kernel[(parts.numel(),)](x, parts, n, 2048)
    return parts.amax()


def rotate_transpose(x, matrix):
    """Input is a transposed contiguous BF16 [tokens, channels] matrix."""
    channels, tokens = x.shape
    groups = tokens // 16
    output = torch.empty((channels, tokens), device=x.device, dtype=torch.bfloat16)
    repair = torch.empty((channels * groups,), device=x.device, dtype=torch.bool)
    _rht16_kernel[(groups * triton.cdiv(channels, 32),)](
        x, matrix[:, 0].contiguous(), output, repair, channels, tokens, 32)
    indices = repair.nonzero().flatten()
    if indices.numel():
        original = x.view(channels, groups, 16)
        with torch.autocast(x.device.type, enabled=False):
            basis = matrix.float()
            for ids in indices.split(8192):
                values = original[ids // groups, ids % groups].float()
                corrected = (values @ basis).bfloat16()
                output.view(-1, 16).index_copy_(0, ids, corrected)
    return output
