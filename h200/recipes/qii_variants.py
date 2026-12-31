"""Hopper CHON and Metis numerical experiments. GEMMs run in BF16."""
import torch
from torch import nn
from torch.nn import functional as F

from .core import quantize, te_backward


def _q(x, *, tile=1, sr=False):
    # Zero padding is only for the last incomplete NVFP4 block.
    n = x.size(1)
    if n % 16:
        x = F.pad(x, (0, -n % 16))
    return quantize(x.contiguous(), tile=tile, stochastic=sr, metadata=False).value[:, :n]


def patch(x, w):
    """Online HCP (S-O2-B). Each selected column contributes two cross terms."""
    xq, wq = _q(x), _q(w, tile=16)
    rx, rw = x - xq, w - wq
    score = rx.abs().mean(0, dtype=torch.float32) + rw.abs().mean(0, dtype=torch.float32)
    idx = score.topk(max(1, round(.0909 * x.size(1)))).indices
    return (torch.cat((x, xq.index_select(1, idx), rx.index_select(1, idx)), 1),
            torch.cat((w, rw.index_select(1, idx), wq.index_select(1, idx)), 1))


class _HCP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        a, b = patch(x.reshape(-1, x.size(-1)), w)
        return F.linear(_q(a), _q(b, tile=16)).view(*x.shape[:-1], -1)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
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


def spectral_rank(shape):
    return max(1, round(.015 * min(shape)))


def _svd(a):
    k = spectral_rank(a.shape)
    u, s, v = torch.svd_lowrank(a.float(), q=min(k + 8, min(a.shape)), niter=1)
    return u[:, :k].contiguous(), s[:k], v[:, :k].T.contiguous()


def _dynamic(a):
    """Quantize singular vectors and residual separately, keeping singular values."""
    u, s, vt = _svd(a)
    residual = torch.addmm(a.float(), u*s, vt, alpha=-1).to(a.dtype)
    left = _q(u.to(a.dtype), sr=True)
    right = _q(vt.to(a.dtype), sr=True)
    return torch.addmm(_q(residual, sr=True), (left*s).to(a.dtype), right)


class _Metis(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, u, s, vt):
        a = _dynamic(x.flatten(0, -2))
        uq, vq, rq = (_q(t, sr=True) for t in (u, vt, residual))
        ctx.save_for_backward(a, rq, uq, s, vq)
        ctx.shape = x.shape
        return torch.addmm(a @ rq.T, (a @ vq.T) @ s.T, uq.T).view(*x.shape[:-1], -1)

    @staticmethod
    def backward(ctx, g):
        a, rq, uq, s, vq = ctx.saved_tensors
        d = _dynamic(g.reshape(-1, g.shape[-1]))
        # W = R + U S V^T in nn.Linear layout. STE through the encoded operands.
        du, av = d @ uq, a @ vq.T
        dx = torch.addmm(d @ rq, du @ s, vq)
        return dx.view(ctx.shape), d.T @ a, d.T @ (av @ s.T), du.T @ av, (du @ s).T @ a


def metis(x, layer):
    if layer.training:
        return _Metis.apply(x.bfloat16(), layer.weight.bfloat16(), layer.u.bfloat16(),
                            layer.s.bfloat16(), layer.vt.bfloat16())
    # Uniform BF16 evaluation uses the merged effective weight.
    effective = torch.addmm(layer.weight.bfloat16(), layer.u.bfloat16() @ layer.s.bfloat16(),
                            layer.vt.bfloat16())
    return F.linear(x.bfloat16(), effective)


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
                w = mod.weight
                k = spectral_rank(w.shape)
                if split:
                    u, s, vt = _svd(w)
                    # Use the stored factors for the residual subtraction.
                    u, s, vt = u.to(w.dtype), s.diag().to(w.dtype), vt.to(w.dtype)
                    w.sub_((u @ s) @ vt)
                else:
                    u, s, vt = (w.new_zeros(shape) for shape in ((len(w), k), (k, k), (k, w.size(1))))
                mod.u, mod.s, mod.vt = map(nn.Parameter, (u, s, vt))
