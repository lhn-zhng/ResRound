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
    grid = (rows // 16 * triton.cdiv(cols, 256),)
    _tile_kernel[grid](weight, scale, target if target is not None else result, result, cols, 256,
                       plan is not None, saved is not None, cast_master)
    return result, saved


def row_values(raw, scale, inherited, noise, *, out=None):
    result = torch.empty_like(raw, dtype=torch.bfloat16) if out is None else out
    _row_kernel[(triton.cdiv(raw.numel(), 1024),)](raw, scale, noise if noise is not None else result,
                                                   result, raw.numel(), 1024, inherited, noise is not None)
    return result
