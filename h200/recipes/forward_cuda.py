"""Memory traffic reductions for the decoded BF16 projection inputs on Hopper."""
import torch
import triton
import triton.language as tl

from ..native_reference.joint_fit import _codes, _level
from .cuda_quantize import _maximum


@triton.jit
def _peak(X, PARTS, N, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    idx = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    vals = tl.load(X + idx, mask=idx < N, other=0.).to(tl.float32)
    tl.store(PARTS + block, tl.reduce(tl.abs(vals), 0, _maximum))


def absmax(x):
    # Caller guarantees a dense contiguous storage span (including transposes).
    block = 2048
    n = triton.cdiv(x.numel(), block)
    parts = torch.empty(n, dtype=torch.float32, device=x.device)
    with torch.cuda.device(x.device):
        _peak[(n,)](x, parts, x.numel(), block)
    return parts.amax()


@triton.jit
def _sar(X, STD, MEAN, DENSE, OUTLIERS, N, Z: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + idx, mask=idx < N, other=0.).to(tl.float32)
    std = tl.load(STD)
    mask = (tl.abs(x - tl.load(MEAN)) >= std * Z) & (std > 0.)
    tl.store(DENSE + idx, tl.where(mask, 0., x), mask=idx < N)
    tl.store(OUTLIERS + idx, tl.where(mask, x, 0.), mask=idx < N)


def split_outliers(x, std, mean, z):
    dense, outliers = torch.empty_like(x), torch.empty_like(x)
    with torch.cuda.device(x.device):
        _sar[(triton.cdiv(x.numel(), 1024),)](x, std, mean, dense, outliers, x.numel(), z, 1024)
    return dense, outliers


@triton.jit
def _pack_activation(X, GLOBAL, WIDE, N, K: tl.constexpr, GROUPS: tl.constexpr):
    group = tl.program_id(0).to(tl.int64) * GROUPS + tl.arange(0, GROUPS)
    pair = group[:, None] * 16 + tl.arange(0, 16)[None, :]
    row, col = (2 * pair) // K, (2 * pair) % K
    left = tl.load(X + 2 * pair, mask=row < N, other=0.).to(tl.float32)
    right = tl.load(X + 2 * pair + 1, mask=row < N, other=0.).to(tl.float32)
    mean = .5 * (left + right)
    peak = tl.reduce(tl.abs(mean), 1, _maximum)
    g = tl.load(GLOBAL)
    scale = tl.minimum(tl.div_rn(peak, 6. * tl.maximum(g, 1.e-35)), 448.,
                       propagate_nan=tl.PropagateNan.ALL).to(tl.float8e4nv).to(tl.float32) * g
    norm = tl.div_rn(tl.abs(mean), tl.maximum(scale[:, None], 1.e-35))
    level = _level(_codes(norm))
    decoded = tl.where((mean < 0.) & (level != 0.), -level, level) * scale[:, None]
    start = row * (K + K // 2)
    tl.store(WIDE + start + col, left, mask=row < N)
    tl.store(WIDE + start + col + 1, right, mask=row < N)
    tl.store(WIDE + start + K + col // 2, decoded, mask=row < N)


def pack_activation(x, global_scale):
    rows, cols = x.shape
    wide = torch.empty((rows, cols + cols // 2), device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(rows * (cols // 32), 16),)
    with torch.cuda.device(x.device):
        _pack_activation[grid](x, global_scale, wide, rows, cols, 16, enable_fp_fusion=False)
    return wide
