"""Merge the two Qwen3 Megatron BF16 named-parameter exports before training."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from .qwen_model import Qwen
from .qwen_audit import fingerprint


def digest(t):
    return hashlib.sha256(memoryview(t.contiguous().view(torch.uint8).numpy())).hexdigest()


def merge(shards, layers):
    a, b = [dict(s) for s in shards]
    out = {}

    def take(name, target, kind=None):
        key = 'module.module.' + name
        x, y = a.pop(key), b.pop(key)
        if x.dtype != torch.bfloat16 or x.dtype != y.dtype or x.shape != y.shape:
            raise ValueError(key)
        if kind == 'swiglu':
            # Both TP ranks store their local [gate, up] pair.
            g0, u0 = x.chunk(2)
            g1, u1 = y.chunk(2)
            z = torch.cat([g0, g1, u0, u1])
            g, u = z.chunk(2)
            back = [torch.cat(pair) for pair in zip(g.chunk(2), u.chunk(2))]
        elif kind is None:
            z, back = x, (x, x)
        else:
            z = torch.cat([x, y], dim=kind)
            back = z.chunk(2, dim=kind)
        for original, recovered in zip((x, y), back):
            if not torch.equal(original.view(torch.int16), recovered.view(torch.int16)):
                raise ValueError(f"TP2 round-trip mismatch: {key}")
        out[target] = z

    take('embedding.word_embeddings.weight', 'embedding.weight', 0)
    take('decoder.final_layernorm.weight', 'final')
    for i in range(layers):
        src, dst = f'decoder.layers.{i}.', f'layers.{i}.'
        attn = src + 'self_attention.'
        take(attn + 'linear_qkv.layer_norm_weight', dst + 'in_norm')
        take(attn + 'q_layernorm.weight', dst + 'q_norm')
        take(attn + 'k_layernorm.weight', dst + 'k_norm')
        # Complete GQA groups, each [Q0,Q1,Q2,Q3,K,V], are contiguous on each rank.
        take(attn + 'linear_qkv.weight', dst + 'qkv.weight', 0)
        take(attn + 'linear_proj.weight', dst + 'proj.weight', 1)
        take(src + 'mlp.linear_fc1.layer_norm_weight', dst + 'post_norm')
        take(src + 'mlp.linear_fc1.weight', dst + 'fc1.weight', 'swiglu')
        take(src + 'mlp.linear_fc2.weight', dst + 'fc2.weight', 1)
    if a or b:
        raise ValueError("Unexpected TP2 tensors")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="tp0.pt and tp1.pt")
    p.add_argument("output", type=Path)
    p.add_argument("--checks", type=Path, help="Directory of per-rank export JSON audits")
    args = p.parse_args()
    shards = [torch.load(args.directory / f'tp{i}.pt', map_location='cpu', mmap=True,
                         weights_only=True) for i in range(2)]
    if args.checks:
        hashes = [{k: digest(v) for k, v in s.items()} for s in shards]
        for rank in range(8):
            row = json.loads((args.checks / f'export{rank}.json').read_text())
            if (row['tp'] != rank % 2 or not row['checks']['weights']
                    or not all(row['checks'].values()) or hashes[rank % 2] != row['fp']):
                raise ValueError(f"Rank {rank} audit failed")
    with torch.device("meta"):
        net = Qwen("bf16")
    result = merge(shards, net.config.layers)
    net.load_state_dict(result, strict=True, assign=True)
    sha = fingerprint(net)
    print(sha, flush=True)
    with args.output.open("xb") as f:
        torch.save(result, f)


if __name__ == "__main__":
    main()
