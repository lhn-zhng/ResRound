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

from .model import CONFIGS, RECIPES, LanguageModel
from .stream import Windows
from .recipes.weight_cache import weight_cache

def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=CONFIGS, required=True)
    p.add_argument("--recipe", choices=[*RECIPES, "qii"], required=True)
    p.add_argument("--qii-variant", choices=("chon", "metis"))
    p.add_argument("--out", type=Path, required=True)
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--data", type=Path, help="directory containing train.bin and val.bin")
    data.add_argument("--synthetic", action="store_true", help="diagnostics only")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--steps", type=int, help="fixed total LR schedule and training horizon")
    p.add_argument("--stop-after", type=int, help="checkpoint at this step without changing the LR schedule")
    p.add_argument("--micro-batch", type=int, default=1)
    p.add_argument("--global-batch", type=int)
    p.add_argument("--grad-sync", choices=["ddp", "inplace", "overlap"], default="ddp",
                   help="inplace reduces after accumulation; overlap reduces during the final backward")
    p.add_argument("--deterministic", action="store_true",
                   help="use deterministic PyTorch algorithms for paired numerical checks")
    p.add_argument("--weight-cache-mib", type=int, default=0,
                   help="per-GPU cap for reusing deterministic projection weights within one training step")
    p.add_argument("--replay-output-cache-mib", type=int, default=0,
                   help="per-rank budget for retaining FC1 outputs instead of replaying projection GEMMs")
    p.add_argument("--replay-qkv-cache-mib", type=int, default=0,
                   help="per-rank budget for retaining QKV outputs during attention replay")
    p.add_argument("--seed", type=int)
    p.add_argument("--resume", action="store_true", help="resume most recent completed checkpoint")
    p.add_argument("--init-hf", type=Path, help="local Llama-2 7B HF weights, for continued pretraining")
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-batches", type=int, default=2, help="fixed local microbatches per rank at each evaluation")
    memory = p.add_mutually_exclusive_group()
    memory.add_argument("--no-recompute", action="store_true")
    memory.add_argument("--recompute-layers", type=int,
                        help="checkpoint the first N transformer blocks (default: all)")
    p.add_argument("--recompute-attention-layers", type=int,
                   help="recompute attention in the first N of the checkpointed blocks (default: all)")
    args = p.parse_args()
    if args.recipe == "qii":
        args.recipe = "quartet_ii"
    if args.qii_variant and args.recipe != "quartet_ii":
        p.error("--qii-variant requires --recipe qii or quartet_ii")
    if args.qii_variant and (args.weight_cache_mib or args.replay_output_cache_mib or args.replay_qkv_cache_mib):
        p.error("Disable QII weight and projection caches for these variants")
    return args

def token_loss(logits, labels):
    return F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten())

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


class OverlapGradients:
    """Reduce completed gradients during the last backward, in a fixed rank order."""

    def __init__(self, model, world):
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
        self.ready[param] = torch.cuda.current_stream(param.device) if param.is_cuda else None
        # Branches in backward may finish in different orders on different
        # ranks. Do not submit a collective until its fixed slot is ready.
        while self.next_index < len(self.params) and self.params[self.next_index] in self.ready:
            p = self.params[self.next_index]
            stream = self.ready.pop(p)
            with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
                p.grad.div_(self.world)
                self.works.append(dist.all_reduce(p.grad, async_op=True))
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
    if device.type == "cuda":
        payload["cuda_rng"] = torch.cuda.get_rng_state(device)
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
    if min(args.replay_output_cache_mib, args.replay_qkv_cache_mib) < 0:
        raise ValueError("Checkpoint output cache budgets must be nonnegative")
    if args.weight_cache_mib < 0:
        raise ValueError("--weight-cache-mib must be nonnegative")
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local) if args.device == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 hardware required")
    else:
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    if world > 1:
        if device.type == "cuda":
            dist.init_process_group("nccl", device_id=device)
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
    torch.manual_seed(seed)
    # Build on the assigned GPU so eight workers do not materialize eight
    # full FP32 models in node RAM during initialization.
    with torch.device(device):
        net = LanguageModel(cfg, "bf16" if args.qii_variant else args.recipe, not args.no_recompute,
                            recompute_layers=args.recompute_layers,
                            recompute_attention_layers=args.recompute_attention_layers,
                            replay_output_cache_mib=args.replay_output_cache_mib,
                            replay_qkv_cache_mib=args.replay_qkv_cache_mib)
    if args.init_hf and not args.resume:
        if args.model != "7b":
            raise ValueError("--init-hf is for the matching Llama-2 7B architecture")
        from .hf_weights import initialize
        initialize(net, args.init_hf)
    if args.qii_variant:
        from .recipes.qii_variants import install
        signature.update(qii_variant=args.qii_variant, variant_version=2 if args.qii_variant == "metis" else 1)
        install(net, args.qii_variant, split=not args.resume and rank == 0)
    restored = None
    start = 0
    if args.resume:
        restored = committed[-1]
        info = json.loads((restored / "run.json").read_text())
        if info["signature"] != signature:
            raise ValueError("Checkpoint and requested recipe, data, schedule, or parallel configuration differ")
        start = info["step"]
        net.load_state_dict(torch.load(restored / "weights.pt", map_location="cpu", weights_only=True, mmap=True))
    torch.manual_seed(seed + rank)
    use_ddp = world > 1 and args.grad_sync == "ddp"
    if world > 1 and not use_ddp:
        broadcast_model(net)
    overlap = OverlapGradients(net, world) if world > 1 and args.grad_sync == "overlap" else None
    wrapped = DDP(net, device_ids=[local] if device.type == "cuda" else None,
                  gradient_as_bucket_view=True, broadcast_buffers=False) if use_ddp else net
    groups = [{"params": [p for p in net.parameters() if p.ndim > 1], "weight_decay": .1},
              {"params": [p for p in net.parameters() if p.ndim <= 1], "weight_decay": 0.}]
    options = dict(lr=3e-4, betas=(.9, .95), eps=1e-8, foreach=False)
    from .optimizer import adamw_class
    optimizer_class = adamw_class(net.embedding.weight)
    if world > 1:
        from torch.distributed.optim import ZeroRedundancyOptimizer
        # Broadcast one contiguous weight shard per owner in the non-DDP modes.
        shard_views = optimizer_class is not torch.optim.AdamW and not use_ddp
        optimizer = ZeroRedundancyOptimizer(groups, optimizer_class=optimizer_class,
                                            parameters_as_bucket_view=shard_views, **options)
    else:
        optimizer = optimizer_class(groups, **options)
    if restored:
        state = torch.load(restored / f"rank-{rank:04d}.pt", map_location="cpu", weights_only=True)
        (optimizer.optim if world > 1 else optimizer).load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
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
    record(dict(event="start", backend="bf16_matmul_qdq", quantization_kernels=kernel_mode,
                rank_count=world, device=str(device), weight_cache_mib=args.weight_cache_mib,
                replay_output_cache_mib=args.replay_output_cache_mib,
                replay_qkv_cache_mib=args.replay_qkv_cache_mib,
                torch=str(torch.__version__), parameters=sum(p.numel() for p in net.parameters()),
                start=start, **signature))
    if start >= end:
        return
    warmup = max(1, int(steps * (.1 if cfg.gpt2 else .01)))
    minimum = 3e-5 if args.model in ("345m", "1p24b") else 1.5e-5
    for step in range(start + 1, end + 1):
        tick = time.monotonic()
        lr = 3e-4 * step / warmup if step <= warmup else minimum + .5 * (3e-4 - minimum) * (
            1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        with weight_cache(args.weight_cache_mib):
            for micro in range(accum):
                offset = (step - 1) * batch + (micro * world + rank) * args.micro_batch
                x, y = train.batch(offset, args.micro_batch, device)
                ctx = contextlib.nullcontext()
                if micro + 1 < accum and use_ddp:
                    ctx = wrapped.no_sync()
                elif micro + 1 == accum and overlap is not None:
                    ctx = overlap.final_microbatch()
                with ctx:
                    # Each BF16 projection is used once in the forward.
                    # AMP's cast cache would retain another copy of the model.
                    with torch.autocast(device.type, dtype=torch.bfloat16, cache_enabled=args.recipe != "bf16"):
                        loss = token_loss(wrapped(x), y)
                    (loss / accum).backward()
                loss_sum += loss.detach() / accum
        if world > 1 and args.grad_sync == "inplace":
            average_gradients_inplace(net, world)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if args.recipe in {"tetrajet_v2", "awr", "sar_awr"}:
            from .recipes.baselines import after_optimizer_step
            after_optimizer_step(net, optimizer, step)
        if world > 1:
            dist.all_reduce(loss_sum)
        val = float(loss_sum.item() / world)
        elapsed = time.monotonic() - tick
        record(dict(event="train", step=step, tokens=step * batch * cfg.context, loss=val,
                    lr=lr, tokens_per_second=batch * cfg.context / elapsed,
                    peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0))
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
