"""Offline pretraining and comparisons on Hopper. Run from the repository root."""
import argparse
import contextlib
import fcntl
import hashlib
from itertools import chain
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from ascend910b.ops import accelerated as ascend_accelerated
from .model import CONFIGS, RECIPES, LanguageModel
from .stream import Windows
from .recipes.weight_cache import weight_cache

def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=CONFIGS, required=True)
    p.add_argument("--recipe", choices=RECIPES, required=True)
    p.add_argument("--out", type=Path, required=True)
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--data", type=Path, help="directory containing train.bin and val.bin")
    data.add_argument("--synthetic", action="store_true", help="diagnostics only")
    p.add_argument("--device", choices=["cuda", "cpu", "npu"], default="cuda")
    p.add_argument("--steps", type=int, help="fixed total LR schedule and training horizon")
    p.add_argument("--stop-after", type=int, help="checkpoint at this step without changing the LR schedule")
    p.add_argument("--micro-batch", type=int, default=1)
    p.add_argument("--global-batch", type=int)
    p.add_argument("--grad-sync", choices=["ddp", "inplace", "overlap", "owner"], default="ddp",
                   help="owner reduces final gradients to the corresponding optimizer shard during backward")
    p.add_argument("--deterministic", action="store_true",
                   help="use deterministic PyTorch algorithms for paired numerical checks")
    p.add_argument("--weight-cache-mib", type=int, default=0,
                   help="per-GPU cap for reusing deterministic projection weights within one training step")
    p.add_argument("--stage-adam-mib", type=int, default=0, help="per-rank host budget for inactive AdamW moments")
    p.add_argument("--host-pair-cache-mib", type=int, default=0,
                   help="per-rank pinned host memory for shared-residual pair choices beyond the device cache")
    p.add_argument("--host-fc1-cache-mib", type=int, default=0,
                   help="per-rank pinned host memory for reusing BF16 FC1 outputs during Ascend replay")
    p.add_argument("--host-qkv-cache-mib", type=int, default=0,
                   help="per-rank pinned host memory for reusing BF16 QKV outputs during Ascend replay")
    p.add_argument("--replay-output-cache-mib", type=int, default=0,
                   help="per-rank budget for retaining FC1 outputs instead of replaying projection GEMMs")
    p.add_argument("--replay-qkv-cache-mib", type=int, default=0,
                   help="per-rank budget for retaining QKV outputs during attention replay")
    p.add_argument("--seed", type=int)
    p.add_argument("--resume", action="store_true", help="resume most recent completed checkpoint")
    p.add_argument("--init-hf", type=Path, help="local Llama-2 7B HF weights, for continued pretraining")
    p.add_argument("--trace-memory", action="store_true", help="write rank-local NPU allocator samples during the step")
    p.add_argument("--benchmark-only", action="store_true",
                   help="record training steps in a fresh timing directory, without checkpoint or validation I/O")
    p.add_argument("--benchmark-frozen-tetra", action="store_true",
                   help="time the frozen mixed-channel layout using a fixed diagnostic permutation")
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-batches", type=int, default=2, help="fixed local microbatches per rank at each evaluation")
    memory = p.add_mutually_exclusive_group()
    p.add_argument("--projection-checkpoint-layers", type=int,
                   help="retain attention/MLP activations and checkpoint individual linears in N blocks")
    p.add_argument("--split-checkpoint-layers", type=int,
                   help="checkpoint attention and MLP separately in N additional blocks")
    memory.add_argument("--no-recompute", action="store_true")
    memory.add_argument("--recompute-layers", type=int,
                        help="checkpoint the first N transformer blocks (default: all)")
    p.add_argument("--recompute-attention-layers", type=int,
                   help="recompute attention in the first N of the checkpointed blocks (default: all)")
    return p.parse_args()

def token_loss(logits, labels, *, unmasked_training=False):
    values, targets = logits.flatten(0, 1).float(), labels.flatten()
    if unmasked_training and ascend_accelerated(logits) and 0 < targets.numel() <= 200_000:
        import torch_npu
        # Windows provides valid token IDs for all positions. Keep loss and log probabilities in FP32.
        with torch.autocast("npu", enabled=False):
            return torch_npu.npu_cross_entropy_loss(values, targets, reduction="mean")[0].reshape(())
    return F.cross_entropy(values, targets)

def barrier():
    if dist.is_initialized():
        dist.barrier()

@torch.no_grad()
def broadcast_model(model):
    for tensor in chain(model.parameters(), model.buffers()):
        if tensor.numel():
            dist.broadcast(tensor, src=0)


@torch.no_grad()
def average_gradients_inplace(model, world):
    # The trainer uses every trainable parameter on every rank. Check once
    # before ordered collectives so a missing gradient cannot hang a peer.
    params = [p for p in model.parameters() if p.requires_grad]
    ready = torch.tensor(int(all(p.grad is not None for p in params)),
                         dtype=torch.int32, device=params[0].device)
    dist.all_reduce(ready, op=dist.ReduceOp.MIN)
    if not ready.item():
        raise RuntimeError("inplace gradient sync requires a gradient for every trainable parameter")
    for p in params:
        p.grad.div_(world)
        dist.all_reduce(p.grad)


class GradientOwners:
    """Map replicated parameters to the actual ZeRO optimizer partition."""

    def __init__(self, model, local_optimizer):
        params = [p for p in model.parameters() if p.requires_grad]
        owned = {p for group in local_optimizer.param_groups for p in group["params"]}
        self.rank = dist.get_rank()
        self.device = params[0].device
        membership = torch.tensor([p in owned for p in params], dtype=torch.int32, device=self.device)
        table = torch.stack((membership, membership * self.rank))
        dist.all_reduce(table)
        counts, owners = table.tolist()
        if any(n != 1 for n in counts):
            raise RuntimeError("Every trainable parameter needs exactly one optimizer owner")
        self.owner = dict(zip(params, owners))
        indices = [i for i, p in enumerate(params) if p in owned]
        self.indices = torch.tensor(indices, dtype=torch.long, device=self.device)
        self.local = [params[i] for i in indices]

    @torch.no_grad()
    def clip(self):
        # Preserve clip_grad_norm_'s parameter order and FP32 two-stage L2 norm.
        norms = torch.zeros(len(self.owner), device=self.device, dtype=torch.float32)
        grads = [p.grad for p in self.local]
        if grads:
            norms.index_copy_(0, self.indices, torch.stack(torch._foreach_norm(grads, 2)))
        dist.all_reduce(norms)
        total = torch.linalg.vector_norm(norms)
        if not torch.isfinite(total).item():
            raise RuntimeError("Nonfinite global gradient norm")
        if grads:
            torch._foreach_mul_(grads, (1. / (total + 1e-6)).clamp(max=1.))


class OverlapGradients:
    """Reduce completed gradients during the last backward, in a fixed rank order."""

    def __init__(self, model, world, owners=None):
        self.owners = owners
        self.world = world
        self.params = list(reversed([p for p in model.parameters() if p.requires_grad]))
        self.active = False
        self.ready = {}
        self.works = []
        self.next_index = 0
        for p in self.params:
            p.register_post_accumulate_grad_hook(self._grad_ready)

    @torch.no_grad()
    def _grad_ready(self, param):
        if not self.active:
            return
        runtime = getattr(torch, param.device.type, None)
        stream = runtime.current_stream(param.device) if param.device.type in ("cuda", "npu") else None
        self.ready[param] = stream
        # Branches in backward may finish in different orders on different
        # ranks. Do not submit a collective until its fixed slot is ready.
        while self.next_index < len(self.params) and self.params[self.next_index] in self.ready:
            p = self.params[self.next_index]
            stream = self.ready.pop(p)
            with runtime.stream(stream) if stream is not None else contextlib.nullcontext():
                p.grad.div_(self.world)
                if self.owners is None:
                    work = dist.all_reduce(p.grad, async_op=True)
                else:
                    work = dist.reduce(p.grad, dst=self.owners.owner[p], async_op=True)
                self.works.append(work)
            self.next_index += 1

    @contextlib.contextmanager
    def final_microbatch(self):
        self.active = True
        try:
            yield
            if self.next_index != len(self.params):
                raise RuntimeError("overlap requires all trainable parameters in the final backward")
            for work in self.works:
                work.wait()
            if self.owners is not None:
                for p in self.params:
                    if self.owners.owner[p] != self.owners.rank:
                        p.grad = None
        finally:
            self.active = False
            self.ready.clear()
            self.works.clear()
            self.next_index = 0


def fingerprint(directory):
    if directory is None:
        return "synthetic-v1"
    h = hashlib.sha256()
    for name in ("train.bin", "val.bin"):
        file = directory / name
        h.update(str(file.stat().st_size).encode())
        with file.open("rb") as f:
            h.update(f.read(65536))
            f.seek(max(0, file.stat().st_size - 65536))
            h.update(f.read())
    for name in ("manifest.json", "SHA256SUMS"):
        if (directory / name).is_file():
            h.update((directory / name).read_bytes())
    return h.hexdigest()

def save(root, net, optimizer, rank, world, device, step, signature):
    pending = root / f".pending-{step:07d}"
    final = root / f"step-{step:07d}"
    if rank == 0:
        pending.mkdir(exist_ok=True)
        torch.save(net.state_dict(), pending / "weights.pt")
    barrier()
    local_opt = optimizer.optim if world > 1 else optimizer
    payload = dict(optimizer=local_opt.state_dict(), cpu_rng=torch.get_rng_state())
    if device.type in ("cuda", "npu"):
        payload[device.type + "_rng"] = getattr(torch, device.type).get_rng_state(device)
    torch.save(payload, pending / f"rank-{rank:04d}.pt")
    barrier()
    if rank == 0:
        (pending / "run.json").write_text(json.dumps({"signature": signature, "step": step}, sort_keys=True))
        pending.rename(final)
        tmp = root / ".latest"
        tmp.write_text(final.name)
        os.replace(tmp, root / "latest")
    barrier()

def run():
    args = arguments()
    if args.benchmark_frozen_tetra and (not args.benchmark_only or args.recipe != "tetrajet_v2"):
        raise ValueError("--benchmark-frozen-tetra requires a TetraJet benchmark")
    if args.benchmark_only and args.resume:
        raise ValueError("Use a fresh output directory for a benchmark")
    if min(args.replay_output_cache_mib, args.replay_qkv_cache_mib, args.host_fc1_cache_mib,
           args.host_qkv_cache_mib, args.host_pair_cache_mib) < 0:
        raise ValueError("Checkpoint output cache budgets must be nonnegative")
    if args.host_pair_cache_mib and (args.device != "npu" or args.model != "7b" or args.recipe != "shared_residual"
                                     or not args.weight_cache_mib or os.environ.get("ASCEND_STEP_OPT", "1") != "1"
                                     or os.environ.get("ASCEND_REPLAY_OPT", "1") != "1"
                                     or os.environ.get("ASCEND_ACCEL", "1") != "1"):
        raise ValueError("--host-pair-cache-mib requires accelerated 7B shared residual and a weight cache")
    if (args.host_fc1_cache_mib or args.host_qkv_cache_mib) and (args.device != "npu" or os.environ.get("ASCEND_ACCEL", "1") != "1"):
        raise ValueError("Host activation caches require accelerated NPU training")
    if args.stage_adam_mib < 0:
        raise ValueError("--stage-adam-mib must be nonnegative")
    if args.weight_cache_mib < 0:
        raise ValueError("--weight-cache-mib must be nonnegative")
    if args.deterministic:
        if args.device == "cuda":
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if args.device == "npu":
        import torch_npu
        from ascend910b import RECIPES as npu_recipes
        if args.recipe not in npu_recipes:
            raise ValueError(f"910B recipes: {', '.join(npu_recipes)}")
        if os.environ.get("ASCEND_TE_RHT", "mm") not in ("mm", "butterfly"):
            raise ValueError("ASCEND_TE_RHT must be mm or butterfly")
        if os.environ.get("ASCEND_QDQ", "direct") not in ("reference", "direct", "triton"):
            raise ValueError("ASCEND_QDQ must be reference, direct, or triton")
        for key in ("ASCEND_ACCEL", "ASCEND_GRAPH", "ASCEND_REPLAY_OPT", "ASCEND_STEP_OPT", "ASCEND_BACKWARD_OPT"):
            if key in os.environ and os.environ[key] not in ("0", "1"):
                raise ValueError(f"{key} accepts 0 or 1")
    device = torch.device(args.device, local) if args.device != "cpu" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 hardware required")
    elif device.type == "npu":
        torch.npu.set_device(device)
        # Keep FP32 rotations/reductions at the precision of the source recipe.
        torch.npu.matmul.allow_hf32 = False
    else:
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    if world > 1:
        if device.type == "cuda":
            dist.init_process_group("nccl", device_id=device)
        elif device.type == "npu":
            dist.init_process_group("hccl")
        else:
            dist.init_process_group("gloo")
    cfg = CONFIGS[args.model]
    small = args.model == "smoke"
    default_steps = {"smoke": 4, "345m": 17167, "1p24b": 47684, "7b": 4000}
    steps = args.steps if args.steps is not None else default_steps[args.model]
    batch = args.global_batch if args.global_batch is not None else (
        world * args.micro_batch if small else 256 if args.model == "1p24b" else 512)
    seed = args.seed if args.seed is not None else (42 if cfg.gpt2 else 1234)
    if min(steps, batch, args.micro_batch, args.eval_every, args.save_every, args.eval_batches) < 1:
        raise ValueError("steps, batch and intervals must be positive")
    if batch % (world * args.micro_batch):
        raise ValueError("global batch must be divisible by world size times microbatch")
    end = steps if args.stop_after is None else args.stop_after
    if not 0 < end <= steps:
        raise ValueError("stop-after must be in [1, steps]")
    accum = batch // (world * args.micro_batch)
    train = Windows(args.data / "train.bin" if args.data else None, cfg.context, cfg.vocab, seed)
    valid = Windows(args.data / "val.bin" if args.data else None, cfg.context, cfg.vocab, seed + 2000000000)
    signature = dict(model=args.model, recipe=args.recipe, seed=seed, steps=steps, batch=batch, micro=args.micro_batch,
                     world=world, data=fingerprint(args.data),
                     recompute=not args.no_recompute and args.recompute_layers != 0, eval_batches=args.eval_batches)
    if device.type == "npu":
        signature.update(device_type="npu", ascend_accel=os.environ.get("ASCEND_ACCEL", "1"),
                         ascend_graph=os.environ.get("ASCEND_GRAPH", "0"))
    if args.recompute_layers is not None:
        if not 0 <= args.recompute_layers <= cfg.layers:
            raise ValueError(f"--recompute-layers must be between 0 and {cfg.layers}")
        if 0 < args.recompute_layers < cfg.layers:
            signature["recompute_layers"] = args.recompute_layers
    full_replay = args.recompute_layers if args.recompute_layers is not None else cfg.layers
    if args.no_recompute:
        full_replay = 0
    if args.recompute_attention_layers is not None:
        if not 0 <= args.recompute_attention_layers <= full_replay:
            raise ValueError("--recompute-attention-layers must be between 0 and the number of checkpointed blocks")
        if args.recompute_attention_layers != full_replay:
            signature["recompute_attention_layers"] = args.recompute_attention_layers
    if args.deterministic:
        signature["deterministic"] = True
    if args.grad_sync != "ddp":
        signature["grad_sync"] = args.grad_sync
    if args.recipe == "tetrajet_v2":
        signature["reset_start"] = int(os.environ.setdefault(
            "H200_TETRA_RESET_START", "30400" if args.model == "1p24b" else "11000"))
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # One rank owns the directory lock throughout the job. A killed job releases it.
    if rank == 0:
        lock = (output / ".writer.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    barrier()
    committed = sorted(p for p in output.glob("step-*") if (p / "run.json").is_file())
    if args.resume and not committed:
        raise FileNotFoundError(f"No complete checkpoint in {output}")
    if not args.resume and (committed or (output / "metrics.jsonl").exists()):
        raise FileExistsError(f"Choose a fresh output directory or --resume: {output}")
    restored = committed[-1] if args.resume else None
    info = json.loads((restored / "run.json").read_text()) if restored else None
    eligible = full_replay if args.recompute_attention_layers is None else args.recompute_attention_layers
    projection_layers = args.projection_checkpoint_layers
    if projection_layers is None:
        if restored:
            projection_layers = info["signature"].get("projection_checkpoint_layers", 0)
        else:
            projection_layers = int(device.type == "npu" and args.model == "7b" and args.micro_batch == 1
                                    and eligible > 0 and os.environ.get("ASCEND_ACCEL", "1") == "1"
                                    and os.environ.get("ASCEND_REPLAY_OPT", "1") == "1"
                                    and not (args.replay_output_cache_mib or args.replay_qkv_cache_mib))
    if not 0 <= projection_layers <= eligible:
        raise ValueError("--projection-checkpoint-layers exceeds the fully checkpointed layers")
    if projection_layers:
        signature["projection_checkpoint_layers"] = projection_layers
    split_layers = args.split_checkpoint_layers
    if split_layers is None:
        if restored:
            split_layers = info["signature"].get("split_checkpoint_layers", 0)
        elif (device.type == "npu" and args.model == "7b" and args.micro_batch == 1
              and os.environ.get("ASCEND_STEP_OPT", "1") == "1" and os.environ.get("ASCEND_REPLAY_OPT", "1") == "1"
              and os.environ.get("ASCEND_ACCEL", "1") == "1" and os.environ.get("ASCEND_BACKWARD_OPT", "1") == "1"):
            split_layers = min(4, eligible - projection_layers)
        else:
            split_layers = 0
    if not 0 <= split_layers <= eligible - projection_layers:
        raise ValueError("--split-checkpoint-layers exceeds the remaining fully checkpointed layers")
    if split_layers:
        signature["split_checkpoint_layers"] = split_layers
    torch.manual_seed(seed)
    # Build on the assigned GPU so eight workers do not materialize eight
    # full FP32 models in node RAM during initialization.
    with torch.device(device):
        net = LanguageModel(cfg, args.recipe, not args.no_recompute,
                            recompute_layers=args.recompute_layers,
                            recompute_attention_layers=args.recompute_attention_layers,
                            replay_output_cache_mib=args.replay_output_cache_mib,
                            replay_qkv_cache_mib=args.replay_qkv_cache_mib,
                            projection_checkpoint_layers=projection_layers, split_checkpoint_layers=split_layers,
                            host_fc1_cache_mib=args.host_fc1_cache_mib, host_qkv_cache_mib=args.host_qkv_cache_mib)
    if args.init_hf and not args.resume:
        if args.model != "7b":
            raise ValueError("--init-hf is for the matching Llama-2 7B architecture")
        from .hf_weights import initialize
        initialize(net, args.init_hf)
    if args.benchmark_frozen_tetra:
        from .recipes.tetrajet import TetraLinear
        generator = torch.Generator(device="cpu").manual_seed(seed)
        for layer in net.modules():
            if isinstance(layer, TetraLinear):
                order = torch.randperm(layer.in_features, generator=generator)
                layer.channel_order.copy_(order)
                layer._ranking_phase = 2
                layer.phase.fill_(2)
        signature["benchmark_tetra_layout"] = "synthetic_frozen_permutation"
    start = 0
    if restored:
        if info["signature"] != signature:
            raise ValueError("Checkpoint and requested recipe, data, schedule, or parallel configuration differ")
        start = info["step"]
        net.load_state_dict(torch.load(restored / "weights.pt", map_location="cpu", weights_only=True, mmap=True))
    torch.manual_seed(seed + rank)
    use_ddp = world > 1 and args.grad_sync == "ddp"
    if world > 1 and not use_ddp:
        broadcast_model(net)
    wrapped = DDP(net, device_ids=[local] if device.type in ("cuda", "npu") else None,
                  gradient_as_bucket_view=True, broadcast_buffers=False) if use_ddp else net
    groups = [{"params": [p for p in net.parameters() if p.ndim > 1], "weight_decay": .1},
              {"params": [p for p in net.parameters() if p.ndim <= 1], "weight_decay": 0.}]
    options = dict(lr=3e-4, betas=(.9, .95), eps=1e-8, foreach=False)
    from .optimizer import adamw_class
    optimizer_class = adamw_class(net.embedding.weight)
    from ascend910b.ops import accelerated
    if accelerated(net.embedding.weight):
        options["foreach"] = True
    if args.stage_adam_mib:
        from ascend910b.staged_adamw import StagedAdamW
        optimizer_class = StagedAdamW
    if world > 1:
        from torch.distributed.optim import ZeroRedundancyOptimizer
        # Broadcast one contiguous weight shard per owner in the non-DDP modes.
        shard_views = (optimizer_class is not torch.optim.AdamW or accelerated(net.embedding.weight)) and not use_ddp
        optimizer = ZeroRedundancyOptimizer(groups, optimizer_class=optimizer_class,
                                            parameters_as_bucket_view=shard_views, **options)
    else:
        optimizer = optimizer_class(groups, **options)
    if args.stage_adam_mib:
        (optimizer.optim if world > 1 else optimizer).configure_staging(args.stage_adam_mib)
    owners = GradientOwners(net, optimizer.optim) if world > 1 and args.grad_sync == "owner" else None
    overlap = OverlapGradients(net, world, owners) if world > 1 and args.grad_sync in ("overlap", "owner") else None
    if restored:
        state = torch.load(restored / f"rank-{rank:04d}.pt", map_location="cpu", weights_only=True)
        (optimizer.optim if world > 1 else optimizer).load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type in ("cuda", "npu"):
            getattr(torch, device.type).set_rng_state(state[device.type + "_rng"], device)
        del state
    from .recipes.core import set_rounding_counter
    set_rounding_counter(start * accum * cfg.layers * 4)
    def record(data):
        if rank == 0:
            row = json.dumps(data, allow_nan=False)
            print(row, flush=True)
            with (output / "metrics.jsonl").open("a") as f:
                f.write(row + "\n")
    from .recipes.acceleration import enabled
    kernel_mode = "bf16" if args.recipe == "bf16" else (
        "fused_available" if enabled(net.embedding.weight) else "torch_reference")
    platform_info = {}
    if device.type == "npu":
        from ascend910b.ops import qdq_mode
        platform_info.update(ascend_te_rht=os.environ.get("ASCEND_TE_RHT", "mm"), ascend_qdq=qdq_mode(net.embedding.weight), torch_npu=str(torch_npu.__version__), npu_model=torch.npu.get_device_name(local),
                             ascend_replay_opt=os.environ.get("ASCEND_REPLAY_OPT", "1"),
                             ascend_step_opt=os.environ.get("ASCEND_STEP_OPT", "1"),
                             ascend_backward_opt=os.environ.get("ASCEND_BACKWARD_OPT", "1"))
        kernel_mode = "npu_bf16" if args.recipe == "bf16" else "npu_software_qdq"
    pair_bytes = 0
    from ascend910b.ops import step_optimized
    if args.model == "7b" and args.recipe == "shared_residual" and step_optimized(net.embedding.weight):
        reserved = sum(layer.impl.weight.numel() // 16 + 4 for block in net.blocks
                       for layer in (block.qkv, block.proj, block.fc1, block.fc2))
        pair_bytes = max(0, args.weight_cache_mib * 2**20 - reserved)
    record(dict(event="start", backend="bf16_matmul_qdq", quantization_kernels=kernel_mode,
                rank_count=world, device=str(device), staged_adam_bytes=getattr(optimizer.optim if world > 1 else optimizer, "staged_bytes", 0),
                weight_cache_mib=args.weight_cache_mib,
                replay_output_cache_mib=args.replay_output_cache_mib, host_fc1_cache_mib=args.host_fc1_cache_mib,
                host_qkv_cache_mib=args.host_qkv_cache_mib, pair_cache_device_bytes=pair_bytes,
                host_pair_cache_mib=args.host_pair_cache_mib,
                replay_qkv_cache_mib=args.replay_qkv_cache_mib,
                torch=str(torch.__version__), parameters=sum(p.numel() for p in net.parameters()),
                start=start, **platform_info, **signature))
    if start >= end:
        return
    warmup = max(1, int(steps * (.1 if cfg.gpt2 else .01)))
    minimum = 3e-5 if args.model in ("345m", "1p24b") else 1.5e-5
    phase_events = []
    if device.type == "npu" and args.benchmark_only and os.environ.get("ASCEND_PHASE_TIMING") == "1":
        phase_events = [[torch.npu.Event(enable_timing=True) for _ in range(3)] for _ in range(accum)]
    profile_step = int(os.environ.get("ASCEND_QDQ_PROFILE_STEP", 0)) if device.type == "npu" and args.benchmark_only else 0
    trace_memory = args.trace_memory and device.type == "npu"
    def memory_sample(stage, micro=None):
        sample = dict(step=step, stage=stage, micro=micro, allocated=torch.npu.memory_allocated(device),
                      reserved=torch.npu.memory_reserved(device), peak=torch.npu.max_memory_allocated(device))
        with (output / f"memory-rank-{rank:04d}.jsonl").open("a") as f:
            f.write(json.dumps(sample) + "\n")

    for step in range(start + 1, end + 1):
        if device.type == "npu":
            torch.npu.synchronize(device)
        if trace_memory:
            memory_sample("step_start")
        tick = time.monotonic()
        lr = 3e-4 * step / warmup if step <= warmup else minimum + .5 * (3e-4 - minimum) * (
            1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        timing = contextlib.nullcontext()
        if rank == 0 and step == profile_step:
            from ascend910b.profile_qdq import profile
            timing = profile(output / "qdq_profile.json", step)
        with timing as phase, weight_cache(args.weight_cache_mib, pair_bytes=pair_bytes, host_pair_mib=args.host_pair_cache_mib):
            for micro in range(accum):
                offset = (step - 1) * batch + (micro * world + rank) * args.micro_batch
                x, y = train.batch(offset, args.micro_batch, device)
                ctx = contextlib.nullcontext()
                if micro + 1 < accum and use_ddp:
                    ctx = wrapped.no_sync()
                elif micro + 1 == accum and overlap is not None:
                    ctx = overlap.final_microbatch()
                with ctx:
                    if trace_memory:
                        memory_sample("before_forward", micro)
                    # Each BF16 projection is used once in the forward.
                    # AMP's cast cache would retain another copy of the model.
                    if phase is not None:
                        phase["name"] = "forward"
                    if phase_events:
                        phase_events[micro][0].record()
                    with torch.autocast(device.type, dtype=torch.bfloat16, cache_enabled=args.recipe != "bf16"):
                        loss = token_loss(wrapped(x), y, unmasked_training=True)
                    if phase_events:
                        phase_events[micro][1].record()
                    if phase is not None:
                        phase["name"] = "backward"
                    if trace_memory:
                        memory_sample("before_backward", micro)
                    (loss / accum).backward()
                    if trace_memory:
                        memory_sample("after_backward", micro)
                    if phase_events:
                        phase_events[micro][2].record()
                loss_sum += loss.detach() / accum
        if world > 1 and args.grad_sync == "inplace":
            average_gradients_inplace(net, world)
        if owners is None:
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        else:
            owners.clip()
        if trace_memory:
            memory_sample("before_adamw")
        optimizer.step()
        if trace_memory:
            memory_sample("after_adamw")
        if args.recipe in {"tetrajet_v2", "awr", "sar_awr"}:
            from .recipes.baselines import after_optimizer_step
            after_optimizer_step(net, optimizer, step)
        if world > 1:
            dist.all_reduce(loss_sum)
        val = float(loss_sum.item() / world)
        if device.type == "npu":
            torch.npu.synchronize(device)
        elapsed = time.monotonic() - tick
        peak = getattr(torch, device.type).max_memory_allocated(device) if device.type in ("cuda", "npu") else 0
        phases = {}
        if phase_events:
            phases = {key: sum(events[i].elapsed_time(events[i+1]) for events in phase_events) / 1000
                      for i, key in enumerate(("forward_seconds", "backward_seconds"))}
        if world > 1 and device.type == "npu":
            maxima = torch.tensor([elapsed, peak / 2**20, *phases.values()], dtype=torch.float32, device=device)
            dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
            elapsed, peak_mib, *phase_maxima = maxima.tolist()
            phases = dict(zip(phases, phase_maxima))
            peak = round(peak_mib * 2**20)
        record(dict(event="train", step=step, tokens=step * batch * cfg.context, loss=val,
                    lr=lr, step_seconds=elapsed, tokens_per_second=batch * cfg.context / elapsed,
                    peak_bytes=peak, **phases))
        if args.benchmark_only:
            continue
        if step % args.eval_every == 0 or step == end:
            # Validation uses each BF16 projection once. Reclaim the completed
            # step's gradients and avoid retaining a cast of every weight.
            net.zero_grad(set_to_none=True)
            net.eval()
            total = torch.zeros((), device=device)
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, cache_enabled=False):
                for i in range(args.eval_batches):
                    x, y = valid.batch((i * world + rank) * args.micro_batch, args.micro_batch, device)
                    total += token_loss(net(x), y)
            if world > 1:
                dist.all_reduce(total)
            record(dict(event="validation", step=step, bf16_loss=total.item() / (world * args.eval_batches)))
            net.train()
        if step % args.save_every == 0 or step == end:
            save(output, net, optimizer, rank, world, device, step, signature)

if __name__ == "__main__":
    try:
        run()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
