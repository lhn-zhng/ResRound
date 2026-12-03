"""Torch/Hopper runner for the model dimensions and projection roles of the source runs."""
import math
from contextlib import nullcontext
from functools import partial
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ascend910b import ops as ascend
from .recipes.activations import RMSNorm, split_qkv, swiglu
from .recipes.weight_cache import ProjectionReplayBudget, checkpoint_context


BASELINES = {"quartet_ii", "tetrajet_v2", "awr", "sar_awr"}
REPORT_ABLATIONS = {f"sar_qii_{stage}_{family}" for stage in ("2d", "row16", "wscale", "joint")
                    for family in ("corrected", "full")}
RECIPES = sorted(BASELINES | REPORT_ABLATIONS | {"bf16", "nvfp4", "sar", "strong_no_residual", "shared_residual", "dense_residual"})

@dataclass(frozen=True)
class ModelConfig:
    layers: int
    width: int
    ff: int
    heads: int
    context: int
    vocab: int
    gpt2: bool
    std: float
    dropout: float

CONFIGS = {
    "smoke": ModelConfig(2, 128, 256, 4, 128, 512, False, .01, 0.),
    "345m": ModelConfig(24, 1024, 4096, 16, 1024, 50304, True, .02, .1),
    "1p24b": ModelConfig(22, 2048, 5504, 16, 2048, 32000, False, .02, 0.),
    "7b": ModelConfig(32, 4096, 11008, 32, 2048, 32000, False, .01, 0.),
}

class Projection(nn.Module):
    def __init__(self, inputs, outputs, bias, recipe, role):
        super().__init__()
        self.recipe, self.role = recipe, role
        if recipe in BASELINES:
            from .recipes.baselines import make_linear
            self.impl = make_linear(inputs, outputs, bias, recipe, role)
        else:
            self.impl = nn.Linear(inputs, outputs, bias=bias)

    def forward(self, x, projection_context=None):
        if projection_context is not None:
            context = partial(checkpoint_context, projection_context, omit_terminal_output=True,
                              terminal_role=self.role, defer_backward_weights=ascend.replay_optimized(x))
            return checkpoint(self._project, x, use_reentrant=False, context_fn=context)
        return self._project(x)

    def _project(self, x):
        if not self.training:
            return F.linear(x, self.impl.weight, self.impl.bias)
        if self.recipe == "bf16":
            from .recipes.replay_linear import bf16_linear
            return bf16_linear(x, self.impl.weight, self.impl.bias, self.role)
        if self.recipe in BASELINES:
            return self.impl(x)
        from .recipes.core import linear
        return linear(x, self.impl.weight, self.impl.bias, self.recipe, self.role)

class Block(nn.Module):
    def __init__(self, cfg, recipe):
        super().__init__()
        self.cfg = cfg
        norm = nn.LayerNorm if cfg.gpt2 else RMSNorm
        self.input_norm = norm(cfg.width, eps=1e-5)
        self.post_attention_norm = norm(cfg.width, eps=1e-5)
        self.qkv = Projection(cfg.width, cfg.width * 3, cfg.gpt2, recipe, "qkv")
        self.proj = Projection(cfg.width, cfg.width, cfg.gpt2, recipe, "proj")
        self.fc1 = Projection(cfg.width, cfg.ff if cfg.gpt2 else cfg.ff * 2, cfg.gpt2, recipe, "fc1")
        self.fc2 = Projection(cfg.ff, cfg.width, cfg.gpt2, recipe, "fc2")
        self.dropout = nn.Dropout(cfg.dropout)

    def attention(self, x, rotary, projection_context=None):
        b, t, w = x.shape
        d = w // self.cfg.heads
        # Megatron stores Q, K, V consecutively within each attention head.
        qkv = self.qkv(self.input_norm(x), projection_context).reshape(b, t, self.cfg.heads, 3, d)
        q, k, v = split_qkv(qkv, rotary)
        dropout = self.cfg.dropout if self.training else 0.
        if ascend.accelerated(q):
            attn = ascend.attention(q, k, v, dropout)
        else:
            attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                                  dropout_p=dropout, is_causal=True).transpose(1, 2)
        return x + self.dropout(self.proj(attn.reshape(b, t, w), projection_context))

    def mlp(self, x, projection_context=None):
        mid = self.fc1(self.post_attention_norm(x), projection_context)
        if self.cfg.gpt2:
            mid = F.gelu(mid, approximate="tanh")
        else:
            mid = swiglu(mid)
        return x + self.dropout(self.fc2(mid, projection_context))

    def forward(self, x, rotary, projection_context=None):
        return self.mlp(self.attention(x, rotary, projection_context), projection_context)

class LanguageModel(nn.Module):
    def __init__(self, cfg, recipe, recompute=True, *, recompute_layers=None,
                 recompute_attention_layers=None, replay_output_cache_mib=0, replay_qkv_cache_mib=0,
                 projection_checkpoint_layers=0, split_checkpoint_layers=0, host_fc1_cache_mib=0, host_qkv_cache_mib=0):
        super().__init__()
        if recompute_layers is not None and (not recompute or not 0 <= recompute_layers <= cfg.layers):
            raise ValueError(f"recompute_layers must be between 0 and {cfg.layers} with recompute enabled")
        self.cfg, self.recompute, self.recipe = cfg, recompute, recipe
        self.recompute_layers = (cfg.layers if recompute_layers is None else recompute_layers) if recompute else 0
        self.recompute_attention_layers = (self.recompute_layers if recompute_attention_layers is None
                                           else recompute_attention_layers)
        if not 0 <= self.recompute_attention_layers <= self.recompute_layers:
            raise ValueError("recompute_attention_layers must be between 0 and recompute_layers")
        if not 0 <= projection_checkpoint_layers <= self.recompute_attention_layers:
            raise ValueError("projection checkpoint layers must fit within fully checkpointed layers")
        self.projection_checkpoint_layers = projection_checkpoint_layers
        if not 0 <= split_checkpoint_layers <= self.recompute_attention_layers - projection_checkpoint_layers:
            raise ValueError("split checkpoints must fit in the remaining fully checkpointed layers")
        self.split_checkpoint_layers = split_checkpoint_layers
        self.host_qkv_cache_mib = host_qkv_cache_mib
        if min(replay_output_cache_mib, replay_qkv_cache_mib, host_fc1_cache_mib, host_qkv_cache_mib) < 0:
            raise ValueError("Checkpoint output cache budgets must be nonnegative")
        self.host_fc1_cache_mib = host_fc1_cache_mib
        self.replay_output_cache_mib = replay_output_cache_mib
        self.replay_qkv_cache_mib = replay_qkv_cache_mib
        self.embedding = nn.Embedding(cfg.vocab, cfg.width)
        self.position = nn.Embedding(cfg.context, cfg.width) if cfg.gpt2 else None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg, recipe) for _ in range(cfg.layers))
        self.norm = (nn.LayerNorm if cfg.gpt2 else RMSNorm)(cfg.width, eps=1e-5)
        self.head = nn.Linear(cfg.width, cfg.vocab, bias=False)
        if cfg.gpt2:
            self.head.weight = self.embedding.weight
        generator = torch.Generator(device=self.embedding.weight.device).manual_seed(torch.initial_seed())
        with torch.no_grad():
            for label, p in self.named_parameters():
                if p.ndim == 2:
                    std = cfg.std / math.sqrt(2 * cfg.layers) if label.endswith(("proj.impl.weight", "fc2.impl.weight")) else cfg.std
                    p.normal_(0, std, generator=generator)
                elif label.endswith("bias"):
                    p.zero_()

    def forward(self, ids):
        x = self.embedding(ids).to(torch.bfloat16)
        t = x.shape[1]
        idx = torch.arange(t, device=x.device)
        rotary = None
        if self.position is not None:
            x = x + self.position(idx).to(x.dtype)
        else:
            dim = self.cfg.width // self.cfg.heads
            angles = torch.outer(idx.float(), 10000.0 ** (-torch.arange(0, dim, 2, device=x.device).float() / dim))
            angles = torch.cat([angles, angles], dim=-1)[:, None, :]
            rotary = (angles.cos().to(x.dtype), angles.sin().to(x.dtype))
        x = self.drop(x)
        recompute_context = nullcontext
        if self.recompute and self.training and self.recipe in BASELINES:
            from .recipes.baselines import baseline_recompute
            recompute_context = baseline_recompute
        # FC2 is followed only by the residual add in these blocks.
        # Checkpoint replay needs FC2's saved operands, but its output has no
        # consumer that saves a tensor for backward.
        replay_context = partial(checkpoint_context, recompute_context,
                                 defer_backward_weights=ascend.replay_optimized(x),
                                 omit_terminal_output=self.cfg.dropout == 0 and (x.is_cuda or ascend.accelerated(x)))
        # The last eligible blocks replay first and release retained outputs
        # before earlier blocks run backward.
        retained_outputs = {}
        projection_start = self.recompute_attention_layers - self.projection_checkpoint_layers
        if self.training and (x.is_cuda or ascend.accelerated(x)):
            fc1_width = self.cfg.ff if self.cfg.gpt2 else 2 * self.cfg.ff
            tokens = x.shape[0] * x.shape[1]
            for role, mib, width, limit, host in (
                ("fc1", self.replay_output_cache_mib, fc1_width, self.recompute_layers, False),
                ("qkv", self.replay_qkv_cache_mib, 3 * self.cfg.width, self.recompute_attention_layers, False),
                ("qkv", self.host_qkv_cache_mib, 3 * self.cfg.width, self.recompute_attention_layers, True),
                ("fc1", self.host_fc1_cache_mib, fc1_width, self.recompute_layers, True),
            ):
                if not mib or not limit:
                    continue
                budget = ProjectionReplayBudget(mib, host=host)
                count = budget.remaining // max(1, 2 * tokens * width)
                for i in reversed(range(limit)):
                    if not count:
                        break
                    if projection_start <= i < self.recompute_attention_layers or role in retained_outputs.get(i, {}):
                        continue
                    retained_outputs.setdefault(i, {})[role] = budget
                    count -= 1
        for index, block in enumerate(self.blocks):
            context = replay_context
            if index in retained_outputs:
                context = partial(replay_context, output_budgets=retained_outputs[index])
            if not self.training or index >= self.recompute_layers:
                x = block(x, rotary)
            elif projection_start <= index < self.recompute_attention_layers:
                # Keep attention and activation autograd state. Rebuild only the four linear operands.
                x = block(x, rotary, recompute_context)
            elif projection_start - self.split_checkpoint_layers <= index < projection_start:
                # The saved post-attention residual supplies the MLP replay directly.
                slots = retained_outputs.get(index, {})
                attention = partial(replay_context, terminal_role="proj",
                                    output_budgets={k: v for k, v in slots.items() if k == "qkv"})
                mlp = partial(replay_context, output_budgets={k: v for k, v in slots.items() if k == "fc1"})
                x = checkpoint(block.attention, x, rotary, use_reentrant=False, context_fn=attention)
                x = checkpoint(block.mlp, x, use_reentrant=False, context_fn=mlp)
            elif index < self.recompute_attention_layers:
                x = checkpoint(block, x, rotary, use_reentrant=False,
                               context_fn=context)
            else:
                x = block.attention(x, rotary)
                x = checkpoint(block.mlp, x, use_reentrant=False,
                               context_fn=context)
        return self.head(self.norm(x))
