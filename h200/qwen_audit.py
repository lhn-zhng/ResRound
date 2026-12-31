"""Qwen3-4B portable initialization and audits for the actual training loop."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .qwen_model import Projection

DIRECTORY = Path(__file__).parent / "reference/qwen3_4b"
SNAPSHOTS = {1, 2, 10, 50, 51, 52, 99, 100}


@torch.no_grad()
def initialize(net, path):
    """Rank zero imports the unsharded, signed-off step-zero BF16 weights.

    The sharded optimizer broadcasts them before creating the FP32 masters.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Missing Megatron TP2 initial weights: {path}")
    saved = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
    params = dict(net.named_parameters())
    if set(saved) != set(params):
        raise ValueError("Unexpected names in the TP2 initialization")
    for name, p in params.items():
        value = saved[name]
        if value.shape != p.shape or value.dtype != torch.bfloat16:
            raise ValueError(f"Invalid shape or dtype for {name}")
        p.copy_(value)


def fingerprint(net):
    h = hashlib.sha256()
    for name, p in net.named_parameters():
        h.update(f"{name}|{tuple(p.shape)}|{p.dtype}".encode())
        for chunk in p.detach().view(-1).split(1 << 24):
            h.update(memoryview(chunk.view(torch.uint8).cpu().numpy()))
    return h.hexdigest()


def digest_batch(rows, micro, keys=None):
    """One digest per microbatch of full int64 rows, including next-token targets."""
    result = []
    for i, block in enumerate(rows.split(micro)):
        h = hashlib.sha256(memoryview(block.contiguous().numpy().astype("<i8", copy=False)))
        if keys is not None:
            width = len(keys) // (len(rows) // micro)
            h.update(np.asarray(keys[i*width:(i+1)*width], dtype="<i8").tobytes())
        result.append(h.digest())
    return b"".join(result)


def global_digest(parts):
    """Invert inputs() striping by microbatch, then DP rank."""
    order = np.stack([np.frombuffer(p, dtype=np.uint8).reshape(-1, 32) for p in parts], axis=1)
    return hashlib.sha256(memoryview(order)).hexdigest()


def spaced(t, n=64):
    # Probe fixed logical positions, including the tail.
    x = t.detach().reshape(-1)
    return x[torch.arange(n, device=t.device) * (len(x)-1) // (n-1)].float()


class Audit:
    def __init__(self, net, opt, sig, record, start, rank, world):
        self.net, self.opt, self.record = net, opt, record
        self.rank, self.world = rank, world
        self.device = net.embedding.weight.device
        self.capture = False
        self.probes, self.handles = {}, []

        c = net.config
        variant = sig.get("qii_variant")
        qii = sig["recipe"] == "quartet_ii" and not variant
        projections = [p for p in net.modules() if isinstance(p, Projection)]
        expected = variant or ("quartet_ii_46" if qii else "bf16")
        plans = [expected] * (4 * c.layers)
        if variant == "chon":
            plans[-16:] = ["bf16"] * 16
        if [p.recipe for p in projections] != plans:
            raise RuntimeError("Incorrect Qwen projection recipe or coverage")
        groups = [{k: g[k] for k in ("weight_decay", "betas", "eps")} for g in opt.opt.param_groups]
        self.ref = None
        if sig["data"] != "synthetic":
            self.ref = json.loads((DIRECTORY / "canonical.json").read_text())
            if (sig["data"] != [self.ref["train_id"], self.ref["valid_id"]]
                    or sig["batch"] != 192 or sig["micro"] != 3 or sig["steps"] != 50863
                    or sig["seed"] != 42 or c.length != 4096
                    or sum(p.numel() for k, p in net.named_parameters()
                           if not k.endswith((".u", ".s", ".vt"))) != 4022468096
                    or sig["accel"] != "1" or groups != [
                        dict(weight_decay=wd, betas=(.9, .95), eps=1e-8) for wd in (.1, 0.)]):
                raise ValueError("Qwen100 expects original indexed data, MBS 3, GBS 192 and reference optimizer")
            if qii and not start and rank == 0:
                from .tests.qwen46_fixture import run
                run()
        sha = fingerprint(net)
        if world > 1:
            copies = [None] * world
            dist.all_gather_object(copies, sha)
            if len(set(copies)) != 1:
                raise RuntimeError("Initial parameters differ across replicas")
        if rank == 0:
            if self.ref and not start and variant != "metis" and sha != self.ref["init"]:
                raise RuntimeError("Step-zero parameter mismatch")
            self.record("audit", version=1, step=start, sha256=sha, replicas=world,
                        **({"source_sha256": self.ref["init"]} if variant and self.ref and not start else {}),
                        embedding_tied=True, groups=groups, clip=1., rope_base=1_000_000,
                        projections=len(projections), grid=expected, numpy=np.__version__,
                        cuda=torch.version.cuda, nccl=list(torch.cuda.nccl.version()) if self.device.type == "cuda" else [],
                        tf32=torch.backends.cuda.matmul.allow_tf32)
        if not start and rank == 0:
            modules = {"embedding": net.embedding}
            for i in sorted({0, c.layers//2, c.layers-1}):
                layer = net.layers[i]
                for name in ("qkv", "proj", "fc1", "fc2"):
                    modules[f"{i}.{name}"] = getattr(layer, name)
                modules[f"{i}.output"] = layer
            for name, mod in modules.items():
                self.handles.append(mod.register_forward_hook(self.hook(name)))
        # Positions below refer to the logical (unpadded) bucket. Repartitioning
        # does not change which elements are compared.
        self.selected = []
        for b in opt.buckets:
            length = sum(x.numel() for x in b.views.values())
            n = b.master.numel()
            ix = torch.arange(16, device=self.device) * (length-1) // 15 - rank*n
            self.selected.append((b, ix.clamp(0, n-1), (ix >= 0) & (ix < n)))

    def samples(self, split, step, rows, micro, keys=None):
        part = digest_batch(rows, micro, keys)
        if self.world > 1:
            local = torch.frombuffer(bytearray(part), dtype=torch.uint8).to(self.device)
            full = torch.empty(self.world * len(part), device=self.device, dtype=torch.uint8)
            dist.all_gather_into_tensor(full, local)
            if self.rank:
                return
            parts = [v.numpy().tobytes() for v in full.cpu().chunk(self.world)]
        else:
            parts = [part]
        digest = global_digest(parts)
        if self.ref and digest != self.ref[split][step-1]:
            raise RuntimeError(f"{split} mismatch at step {step} before optimizer update")
        self.record("batch", split=split, step=step, sha256=digest)

    def begin(self, step, rows, micro, keys):
        self.samples("train", step, rows, micro)
        if keys is not None:
            self.samples("rounding", step, rows, micro, keys)

    def hook(self, name):
        def collect(module, args, output):
            if self.capture and name not in self.probes:
                self.probes[name] = spaced(output)
                def backward(g):
                    self.probes[name + ".grad"] = spaced(g)
                if output.requires_grad:
                    output.register_hook(backward)
        return collect

    def finish_probe(self, loss, accum):
        self.capture = False
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.record("probe", step=1, first_loss=loss.item(), samples={
            name: (v * (accum if name.endswith(".grad") else 1)).tolist()
            for name, v in self.probes.items()})
        self.probes.clear()

    @torch.no_grad()
    def before_update(self, step):
        self.old = [b.master[ix] for b, ix, _ in self.selected]

    @torch.no_grad()
    def after_update(self, step, grad):
        values = []
        for old, (b, ix, mask) in zip(self.old, self.selected):
            new = b.master[ix]
            parts = [new-old]
            if step in SNAPSHOTS:
                state = self.opt.opt.state[b.master]
                parts.extend((new, b.master.grad[ix], state["exp_avg"][ix], state["exp_avg_sq"][ix]))
            values.append(torch.where(mask, torch.stack(parts), 0.))
        v = torch.cat(values, dim=1)
        if self.world > 1:
            dist.all_reduce(v)
        if step == 52:
            # Byte-level same-topology restart check on all optimizer shards.
            digest = hashlib.sha256()
            for b in self.opt.buckets:
                state = self.opt.opt.state[b.master]
                for t in (b.master, state["exp_avg"], state["exp_avg_sq"], state["step"].reshape(1)):
                    digest.update(memoryview(t.detach().view(torch.uint8).cpu().numpy()))
            shard = torch.tensor(list(digest.digest()), dtype=torch.uint8, device=self.device)
            if self.world > 1:
                all_shards = shard.new_empty(32 * self.world)
                dist.all_gather_into_tensor(all_shards, shard)
                shard = all_shards
            if self.rank == 0:
                self.record("optimizer", step=step, world=self.world, sha256=hashlib.sha256(
                    memoryview(shard.cpu().numpy())).hexdigest())
        if self.rank == 0:
            self.record("update", step=step, sampled_delta_norm=v[0].norm().item(),
                        clip_factor=min(1., 1./(grad.item()+1.e-6)))
            if step in SNAPSHOTS:
                self.record("snapshot", step=step, samples={
                    name: spaced(t, 128).tolist()
                    for name, t in zip(("delta", "master", "clipped_grad", "m", "v"), v)})
