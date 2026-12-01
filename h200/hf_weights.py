"""Import local Hugging Face Llama-2 7B safetensors before optimizer construction."""
import json
from pathlib import Path

import torch
from safetensors import safe_open

@torch.no_grad()
def initialize(net, directory):
    directory = Path(directory)
    cfg = json.loads((directory / "config.json").read_text())
    model = net.cfg
    expected = dict(model_type="llama", hidden_size=model.width, intermediate_size=model.ff,
                    num_hidden_layers=model.layers, num_attention_heads=model.heads, vocab_size=model.vocab)
    for field, value in expected.items():
        if cfg.get(field) != value:
            raise ValueError(f"Unsupported model configuration: {field}={cfg.get(field)} (expected {value})")
    if (cfg.get("num_key_value_heads", model.heads) != model.heads or cfg.get("rope_scaling")
            or cfg.get("rope_theta", 10000.) != 10000. or abs(cfg.get("rms_norm_eps", 1e-5) - 1e-5) > 1e-10):
        raise ValueError("KV heads, RoPE or RMSNorm settings differ from Llama-2 7B")
    index = directory / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text())["weight_map"]
    else:
        with safe_open(directory / "model.safetensors", framework="pt", device="cpu") as f:
            mapping = {key: "model.safetensors" for key in f.keys()}
    def read(key):
        with safe_open(directory / mapping[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key)
    net.embedding.weight.copy_(read("model.embed_tokens.weight"))
    net.head.weight.copy_(read("lm_head.weight"))
    net.norm.weight.copy_(read("model.norm.weight"))
    for i, block in enumerate(net.blocks):
        prefix = f"model.layers.{i}."
        def weight(name):
            return read(prefix + name + ".weight")
        projections = [weight("self_attn." + p + "_proj").reshape(model.heads, -1, model.width) for p in ("q", "k", "v")]
        block.qkv.impl.weight.copy_(torch.stack(projections, dim=1).reshape(-1, model.width))
        block.proj.impl.weight.copy_(weight("self_attn.o_proj"))
        block.fc1.impl.weight.copy_(torch.cat([weight("mlp.gate_proj"), weight("mlp.up_proj")]))
        block.fc2.impl.weight.copy_(weight("mlp.down_proj"))
        block.input_norm.weight.copy_(weight("input_layernorm"))
        block.post_attention_norm.weight.copy_(weight("post_attention_layernorm"))
