"""Hopper fast paths for Qwen. JIT kernels require PyTorch's matching Triton."""
import torch
import triton
import triton.language as tl


@triton.jit
def _norm(X, W, COS, SIN, Y, DY, DW, N, EPS: tl.constexpr, D: tl.constexpr,
          HEADS: tl.constexpr, STRIDE: tl.constexpr, SEQ: tl.constexpr, GROUPS: tl.constexpr,
          BACK: tl.constexpr, R: tl.constexpr, C: tl.constexpr):
    # Q and K are views into the packed, group-major QKV projection. Read both
    # half-heads directly. This avoids a separate contiguous copy before RoPE.
    row = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.arange(0, C)
    ok = (row[:, None] < N) & (col[None, :] < D // 2)
    base = (row // HEADS) * STRIDE + (row % HEADS) * D
    off = base[:, None] + col[None, :]
    dst = row[:, None] * D + col[None, :]
    a = tl.load(X + off, ok, 0.).to(tl.float32)
    b = tl.load(X + off + D//2, ok, 0.).to(tl.float32)
    u = tl.load(W + col, col < D//2, 0.).to(tl.float32)
    v = tl.load(W + col + D//2, col < D//2, 0.).to(tl.float32)
    inv = tl.rsqrt(tl.sum(a*a + b*b, 1) / D + EPS)
    a, b = a * inv[:, None], b * inv[:, None]
    if SEQ:
        j = (row // (HEADS * GROUPS) % SEQ)[:, None] * (D//2) + col[None, :]
        c = tl.load(COS + j, ok, 0.).to(tl.float32)
        s = tl.load(SIN + j, ok, 0.).to(tl.float32)
    if BACK:
        da = tl.load(DY + dst, ok, 0.).to(tl.float32)
        db = tl.load(DY + dst + D//2, ok, 0.).to(tl.float32)
        if SEQ:
            da, db = c*da + s*db, c*db - s*da
        idx = tl.program_id(0) * D + col
        tl.store(DW + idx, tl.sum(da*a, 0), col < D//2)
        tl.store(DW + idx + D//2, tl.sum(db*b, 0), col < D//2)
        da, db = da*u[None, :], db*v[None, :]
        dot = tl.sum(a*da + b*db, 1) / D
        p = (da - a*dot[:, None]) * inv[:, None]
        q = (db - b*dot[:, None]) * inv[:, None]
    else:
        p, q = a*u[None, :], b*v[None, :]
        if SEQ:
            p, q = p*c - q*s, q*c + p*s
    tl.store(Y + dst, p, ok)
    tl.store(Y + dst + D//2, q, ok)


def _apply_norm(x, w, cos, sin, groups, grad=None):
    d, heads = x.size(-1), x.size(-2)
    n = x.numel() // d
    assert x.ndim == 3 and x.stride(-1) == 1 and (heads == 1 or x.stride(1) == d)
    assert d % 2 == 0 and x.numel() < 2**31
    rows = 16 if d <= 128 else 2
    grid = (triton.cdiv(n, rows),)
    y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    dw = torch.empty((grid[0], d), device=x.device, dtype=torch.float32) if grad is not None else None
    _norm[grid](x, w, cos, sin, y, grad, dw, n, 1.e-6, d, heads, x.stride(0),
                0 if cos is None else len(cos), groups, grad is not None,
                rows, triton.next_power_of_2(d//2), num_warps=4 if d <= 128 else 8)
    return y, None if dw is None else dw.sum(0).to(w.dtype)


class FusedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, cos, sin, groups):
        ctx.save_for_backward(x, w, cos, sin)
        ctx.groups = groups
        return _apply_norm(x, w, cos, sin, groups)[0]

    @staticmethod
    def backward(ctx, grad):
        dx, dw = _apply_norm(*ctx.saved_tensors, ctx.groups, grad.contiguous())
        return dx, dw, None, None, None


@triton.jit
def _partial_lse(Z, Part, V: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    z = tl.load(Z + row.to(tl.int64) * V + i, i < V, -float("inf")).to(tl.float32)
    peak = tl.max(z, 0)
    lse = peak + tl.log(tl.sum(tl.exp(z - peak), 0))
    tl.store(Part + row * tl.cdiv(V, BLOCK) + tl.program_id(1), lse)


@triton.jit
def _loss(Z, Part, Labels, LSE, Loss, V: tl.constexpr, BLOCK: tl.constexpr, TILES: tl.constexpr):
    row = tl.program_id(0)
    ids = tl.arange(0, TILES)
    chunks: tl.constexpr = tl.cdiv(V, BLOCK)
    z = tl.load(Part + row * chunks + ids, ids < chunks, -float("inf"))
    peak = tl.max(z, 0)
    lse = peak + tl.log(tl.sum(tl.exp(z - peak), 0))
    target = tl.load(Labels + row)
    truth = tl.load(Z + row.to(tl.int64) * V + target).to(tl.float32)
    tl.store(LSE + row, lse)
    tl.store(Loss + row, lse - truth)


@triton.jit
def _dz(Z, Labels, LSE, Scale, N, V: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    addr = Z + row.to(tl.int64) * V + i
    z = tl.load(addr, i < V, -float("inf")).to(tl.float32)
    p = tl.exp(z - tl.load(LSE + row))
    truth = tl.load(Labels + row)
    tl.store(addr, (p - (i == truth).to(tl.float32)) * (tl.load(Scale) / N), i < V)


class HeadLoss(torch.autograd.Function):
    """Keep only BF16 logits, then reuse their private storage for dLogits."""
    @staticmethod
    def forward(ctx, x, weight, labels):
        n, v = labels.numel(), weight.shape[0]
        block = 4096
        chunks = triton.cdiv(v, block)
        z = x.view(n, -1) @ weight.T
        part = torch.empty((n, chunks), device=x.device, dtype=torch.float32)
        lse = part.new_empty(n)
        loss = part.new_empty(n)
        _partial_lse[(n, chunks)](z, part, v, block)
        _loss[(n,)](z, part, labels, lse, loss, v, block, triton.next_power_of_2(chunks),
                    num_warps=1)
        ctx.save_for_backward(x, weight, z, labels, lse)
        return loss.mean()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, w, z, labels, lse = ctx.saved_tensors
        n, v = z.shape
        _dz[(n, triton.cdiv(v, 4096))](z, labels, lse, grad, n, v, 4096)
        torch.autograd.graph.increment_version(z)
        return (z @ w).view_as(x), z.T @ x.view(n, -1), None
