"""Qwen3 dense pretraining. Input/output weights are tied as in the 40B run."""
from dataclasses import dataclass
import math
import os

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .recipes.core import linear
from .recipes.acceleration import enabled
from .recipes.activations import swiglu


@dataclass(frozen=True)
class Config:
    layers: int = 36
    width: int = 2560
    ff: int = 9728
    heads: int = 32
    groups: int = 8
    dim: int = 128
    vocab: int = 151936
    length: int = 4096


def norm(x, w, cos=None, sin=None, groups=1):
    if enabled(x):
        from .qwen_cuda import FusedNorm
        return FusedNorm.apply(x, w, cos, sin, groups)
    z = F.rms_norm(x.float(), (x.shape[-1],), w.float(), eps=1e-6)
    if cos is not None:
        a, b = z.view(-1, len(cos), groups*x.size(1), x.size(-1)).chunk(2, -1)
        c, s = cos[:, None, :], sin[:, None, :]
        z = torch.cat((a*c - b*s, b*c + a*s), -1).reshape_as(x)
    return z.to(x.dtype)


class Projection(nn.Linear):
    def __init__(self, inputs, outputs, recipe):
        super().__init__(inputs, outputs, bias=False)
        self.recipe = "quartet_ii_46" if recipe == "quartet_ii" else recipe

    def forward(self, x):
        if self.recipe == "metis":
            from .recipes.qii_variants import metis
            return metis(x, self)
        if self.training and self.recipe == "chon":
            from .recipes.qii_variants import chon
            return chon(x, self.weight, self.v_layout)
        if not self.training or self.recipe == "bf16":
            return F.linear(x, self.weight)
        return linear(x, self.weight, None, self.recipe, None)


class Layer(nn.Module):
    def __init__(self, config, recipe, attention):
        super().__init__()
        c = self.c = config
        self.attention = attention
        self.in_norm = nn.Parameter(torch.ones(c.width))
        self.post_norm = nn.Parameter(torch.ones(c.width))
        self.q_norm = nn.Parameter(torch.ones(c.dim))
        self.k_norm = nn.Parameter(torch.ones(c.dim))
        self.qkv = Projection(c.width, (c.heads+2*c.groups)*c.dim, recipe)
        self.proj = Projection(c.heads*c.dim, c.width, recipe)
        self.fc1 = Projection(c.width, 2*c.ff, recipe)
        self.fc2 = Projection(c.ff, c.width, recipe)

    def forward(self, x, cos, sin):
        b, t, _ = x.shape
        c = self.c
        per = c.heads // c.groups
        packed = self.qkv(norm(x, self.in_norm)).view(-1, per+2, c.dim)
        q, k, v = packed.split((per, 1, 1), dim=1)
        q = norm(q, self.q_norm, cos, sin, c.groups).view(b, t, c.heads, c.dim)
        k = norm(k, self.k_norm, cos, sin, c.groups).view(b, t, c.groups, c.dim)
        v = v.view(b, t, c.groups, c.dim)
        if self.attention == "fa3":
            from flash_attn_interface import flash_attn_func
            a = flash_attn_func(q, k, v, causal=True)
            if isinstance(a, tuple):
                a = a[0]
        else:
            a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                               v.transpose(1, 2), is_causal=True,
                                               enable_gqa=True).transpose(1, 2)
        x = x + self.proj(a.reshape(b, t, -1))
        return x + self.fc2(swiglu(self.fc1(norm(x, self.post_norm))))


class Qwen(nn.Module):
    def __init__(self, recipe, attention="sdpa", recompute=0, config=Config()):
        super().__init__()
        c = self.config = config
        if recipe not in ("bf16", "quartet_ii") or not 0 <= recompute <= c.layers:
            raise ValueError("Invalid Qwen recipe or recomputation budget")
        self.recompute = recompute
        self.embedding = nn.Embedding(c.vocab, c.width)
        self.layers = nn.ModuleList(Layer(c, recipe, attention) for _ in range(c.layers))
        self.final = nn.Parameter(torch.ones(c.width))
        inv = 1_000_000. ** (-torch.arange(0, c.dim, 2, dtype=torch.float32) / c.dim)
        angles = torch.outer(torch.arange(c.length, dtype=torch.float32), inv)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        if self.final.is_meta:
            return
        gen = torch.Generator(device=self.final.device).manual_seed(torch.initial_seed())
        with torch.no_grad():
            for name, p in self.named_parameters():
                if p.ndim == 2:
                    scaled = name.endswith(("proj.weight", "fc2.weight"))
                    p.normal_(0., .02 / math.sqrt(2*c.layers) if scaled else .02, generator=gen)

    def forward(self, tokens, labels):
        x = self.embedding(tokens)
        cos, sin = self.cos[:tokens.size(1)], self.sin[:tokens.size(1)]
        for i, layer in enumerate(self.layers):
            if self.training and i < self.recompute:
                variant = getattr(self, 'variant', '')
                options = {}
                if variant == 'metis' and os.getenv("H200_VARIANT_FAST", "1") == "1":
                    from .recipes.qii_variants import metis_contexts
                    options['context_fn'] = metis_contexts
                x = checkpoint(layer, x, cos, sin, use_reentrant=False,
                               preserve_rng_state=bool(variant), **options)
            else:
                x = layer(x, cos, sin)
        x = norm(x, self.final)
        target = labels.contiguous().view(-1)
        if enabled(x):
            from .qwen_cuda import HeadLoss
            return HeadLoss.apply(x.contiguous(), self.embedding.weight, target)
        return F.cross_entropy(F.linear(x.flatten(0, 1), self.embedding.weight).float(), target)
