"""Hopper CHON and Metis numerical experiments. GEMMs run in BF16."""
from contextlib import contextmanager
from contextvars import ContextVar
import os
import torch
from torch import nn
from torch.nn import functional as F

from .core import quantize, te_backward, _absolute_max
from .acceleration import enabled


def _fast(a):
    return (a.is_cuda and os.getenv("H200_VARIANT_FAST", "1") == "1"
            and a.is_contiguous() and a.shape[1] % 16 == 0
            and 0 < a.numel() < 2**31 and enabled(a))


def _q(x, *, tile=1, sr=False):
    # Zero padding is only for the last incomplete NVFP4 block.
    n = x.size(1)
    if n % 16:
        x = F.pad(x, (0, -n % 16))
    return quantize(x.contiguous(), tile=tile, stochastic=sr, metadata=False).value[:, :n]


def patch(x, w, *, encoded=False):
    """Online HCP (S-O2-B). Each selected column contributes two cross terms."""
    if encoded:
        ax, aw = _absolute_max(x), _absolute_max(w)
        xq = quantize(x, amax=ax, metadata=False).value
        wq = quantize(w, amax=aw, tile=16, metadata=False).value
    else:
        xq, wq = _q(x), _q(w, tile=16)
    rx, rw = x - xq, w - wq
    score = rx.abs().mean(0, dtype=torch.float32) + rw.abs().mean(0, dtype=torch.float32)
    idx = score.topk(max(1, round(.0909 * x.size(1)))).indices
    if encoded:
        # BF16 QDQ values cannot exceed the BF16 global maximum. The nearest
        # residual is also bounded by it. A 16-aligned prefix keeps its grid.
        def extend(prefix, first, second, amax, tile):
            tail = torch.cat((first.index_select(1, idx), second.index_select(1, idx)), 1)
            n = tail.size(1)
            tail = F.pad(tail, (0, -n % 16)) if n % 16 else tail
            tail = quantize(tail, tile=tile, amax=amax, metadata=False).value
            return torch.cat((prefix, tail[:, :n]), 1)
        return extend(xq, xq, rx, ax, 1), extend(wq, rw, wq, aw, 16)
    return (torch.cat((x, xq.index_select(1, idx), rx.index_select(1, idx)), 1),
            torch.cat((w, rw.index_select(1, idx), wq.index_select(1, idx)), 1))


class _HCP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        flat = x.reshape(-1, x.size(-1))
        if x.dtype == w.dtype == torch.bfloat16 and _fast(flat) and _fast(w):
            a, b = patch(flat, w, encoded=True)
            return F.linear(a, b).view(*x.shape[:-1], -1)
        a, b = patch(flat, w)
        return F.linear(_q(a), _q(b, tile=16)).view(*x.shape[:-1], -1)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        # CHON Fig. 9 / C.3: HCP only in FPROP, RHT only in WGRAD.
        # For softmax Qwen we use TE's operand-specific rounding and tiles.
        dx, dw = te_backward(g, x, w)
        return dx.view_as(x), dw


def chon(x, w, v_layout):
    if not v_layout:
        return _HCP.apply(x, w)
    # Megatron GQA order [Q...Q,K,V] in each group. Keep only V in BF16.
    groups, dim = v_layout
    grouped = w.view(groups, -1, w.size(1))
    qk = _HCP.apply(x, grouped[:, :-dim].reshape(-1, w.size(1)))
    v = F.linear(x, grouped[:, -dim:].reshape(-1, w.size(1)))
    return torch.cat([a.unflatten(-1, (groups, -1)) for a in (qk, v)], -1).flatten(-2)


# Qwen SVD-Metis, sii-research/Metis 21bcea3 (run_qwen_nvfp4_svdmetis.sh).
# This is independent of the TE/Quartet quantizers, including scale rounding.
METIS_RANK = 16


def _metis_qdq(a, *, sr=False):
    """FP32 1x16 E2M1 simulation. Only decoding uses E4M3-rounded scales."""
    if (a.dtype in (torch.bfloat16, torch.float32) and a.numel() % 2048 == 0
            and (_fast(a) or (a.shape[1] % 16 == 0 and _fast(a.T)))):
        from .paired_eden import metis_row16
        return metis_row16(a, _absolute_max(a), sr)
    n = a.size(-1)
    a = F.pad(a.float(), (0, -n % 16)) if n % 16 else a.float()
    blocks = a.reshape(a.size(0), -1, 16)
    scale = blocks.abs().amax(-1, keepdim=True) / 6 + 1e-9
    # Map the E2M1 magnitudes (0,.5,1,1.5,2,3,4,6) to integer indices.
    z = blocks.abs() / (scale * .5)
    z.sub_((z - 4).relu_() * .5 + (z - 8).relu_() * .25)
    if sr:
        z.add_(torch.rand_like(z) - .5)
    z.round_()
    z.add_((z - 4).relu_() + (z - 6).relu_() * 2)
    step = scale.amax() / 448
    decoded = (scale / step).to(torch.float8_e4m3fn).float() * step
    return (z * blocks.sign() * .5 * decoded).reshape_as(a)[:, :n]


_sketches = ContextVar("metis_checkpoint_sketches", default=None)


@contextmanager
def _use_sketches(sketches, replay):
    token = _sketches.set((sketches, replay))
    try:
        yield
    finally:
        _sketches.reset(token)


def metis_contexts():
    # One non-reentrant checkpoint, one microbatch. Qwen has no dropout.
    # Checkpoint restores external RNG state after the replay. Reuse only
    # this exact forward's X factors, never a different projection/step or G.
    sketches = {}
    return _use_sketches(sketches, False), _use_sketches(sketches, True)


def _dynamic(a, *, sr, key=None):
    """One SVD per logical projection and microbatch, with no history reuse."""
    a = a.float()
    k = min(METIS_RANK, *a.shape)
    cache = None if sr or key is None else _sketches.get()
    if cache is not None and cache[1]:
        u, s, v = cache[0][key]
    else:
        u, s, v = torch.svd_lowrank(a, q=k, niter=2)
        if cache is not None:
            if key in cache[0]:
                raise RuntimeError("Reused Metis projection in a single checkpoint")
            cache[0][key] = (u, s, v)
    diag = s.diag()
    residual = a - (u @ diag) @ v.T
    # The left vectors share scales along tokens, not along the rank.
    left = _metis_qdq(u.T, sr=sr)
    right = _metis_qdq(v.T, sr=sr)
    return (left.T @ diag) @ right + _metis_qdq(residual, sr=sr)


class _MetisResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual):
        a = _dynamic(x.reshape(-1, x.size(-1)), sr=False, key=residual).to(x.dtype)
        rq = _metis_qdq(residual).to(x.dtype)
        ctx.save_for_backward(a, rq)
        ctx.shape = x.shape
        return F.linear(a, rq).view(*x.shape[:-1], -1)

    @staticmethod
    def backward(ctx, g):
        a, rq = ctx.saved_tensors
        d = _dynamic(g.reshape(-1, g.size(-1)), sr=True).to(a.dtype)
        return (d @ rq).view(ctx.shape), d.T @ a


def _projection(x, part, training):
    r, u, s, vt = (t.to(x.dtype) for t in (part.weight, part.u, part.s, part.vt))
    if not training:
        # Uniform BF16 validation, including the effective low-rank weight.
        return F.linear(x, torch.addmm(r, u * s, vt))
    # Ordinary autograd uses the original X and G on this branch.
    low_rank = F.linear(F.linear(x, vt) * s, u)
    return low_rank + _MetisResidual.apply(x, r)


def metis(x, layer):
    if not hasattr(layer, 'parts'):
        return _projection(x, layer, layer.training)
    outputs = [_projection(x, part, layer.training) for part in layer.parts]
    if layer.qkv_groups:
        outputs = [y.unflatten(-1, (layer.qkv_groups, -1)) for y in outputs]
        return torch.cat(outputs, dim=-1).flatten(-2)
    return torch.cat(outputs, dim=-1)


def _factorize(part, split):
    w = part.weight
    k = min(METIS_RANK, *w.shape)
    if split:
        # Truncate the exact reduced SVD once. Subtract in FP32 before storing.
        u, s, vt = torch.linalg.svd(w.float(), full_matrices=False)
        u, s, vt = u[:, :k].contiguous(), s[:k].clone(), vt[:k].contiguous()
        w.copy_(w.float() - (u @ s.diag()) @ vt)
    else:
        u, s, vt = (w.new_zeros(shape) for shape in ((len(w), k), (k,), (k, w.size(1))))
    part.u, part.s, part.vt = (nn.Parameter(t.to(w.dtype)) for t in (u, s, vt))


def _install_metis(mod, role, layout, split):
    # Preserve the external Megatron layout while giving Q, K, V, gate and up
    # independent rank budgets, random sketches and tensor scales.
    if role not in ('qkv', 'fc1'):
        _factorize(mod, split)
        return
    w = mod.weight
    mod.qkv_groups = 0
    if role == 'qkv':
        groups, dim = layout
        mod.qkv_groups = groups
        grouped = w.view(groups, -1, w.size(1))
        chunks = grouped.split((grouped.size(1) - 2 * dim, dim, dim), dim=1)
    else:
        chunks = w.chunk(2, dim=0)
    mod.weight = None
    mod.parts = nn.ModuleList()
    for chunk in chunks:
        part = nn.Module()
        part.weight = nn.Parameter(chunk.reshape(-1, w.size(1)).contiguous())
        _factorize(part, split)
        mod.parts.append(part)


@torch.no_grad()
def install(net, variant, split=True):
    """Install after loading step zero and before constructing ShardedAdam.

    Only rank zero splits W. The bucket broadcast replicates all four parameters.
    On restart, allocate the same shapes and load them from the optimizer shards.
    """
    if variant not in ('chon', 'metis'):
        raise ValueError(variant)
    net.variant = variant
    qwen = hasattr(net, "layers")
    blocks = net.layers if qwen else net.blocks
    layout = ((net.config.groups, net.config.dim) if qwen else
              (net.cfg.heads, net.cfg.width // net.cfg.heads))
    for i, block in enumerate(blocks):
        for role in ('qkv', 'proj', 'fc1', 'fc2'):
            mod = getattr(block, role)
            if mod.recipe != ('quartet_ii_46' if qwen else 'bf16'):
                raise ValueError('Variant already installed or incompatible base module')
            if variant == 'chon':
                mod.recipe = 'bf16' if i >= max(0, len(blocks) - 4) else 'chon'
                mod.v_layout = layout if role == 'qkv' else None
            else:
                mod.recipe = variant
                mod = mod if qwen else mod.impl
                # GPT-2 has a single FC1 (no gated MLP).
                logical_role = 'dense' if not qwen and net.cfg.gpt2 and role == 'fc1' else role
                _install_metis(mod, logical_role, layout, split)
