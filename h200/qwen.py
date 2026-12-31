"""Standalone Qwen3-4B, shared 40B-token schedule for BF16 and simulated Quartet II."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import fcntl
import json
import math
import os
from pathlib import Path
import statistics
import time

import torch
import torch.distributed as dist

from .qwen_data import IndexedWindows
from .qwen_dp import ShardedAdam
from .qwen_model import Config, Qwen
from .recipes import core
from .recipes.weight_cache import weight_cache


STEPS, BATCH = 50863, 192
EVAL = {100, 48500, 49500, 50500, STEPS, *range(1000, 50001, 1000)}


def lr_at(completed):
    # Update i uses the scheduler state after i-1 updates.
    if completed < 1000:
        return 3e-4 * completed / 1000
    return 1.5e-5 + .5 * (3e-4 - 1.5e-5) * (1 + math.cos(math.pi * (completed-1000) / (STEPS-1000)))


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recipe", choices=("bf16", "quartet_ii", "qii"), required=True)
    p.add_argument("--qii-variant", choices=("chon", "metis"),
                   help="Select an alternative Qwen training method under --recipe qii")
    p.add_argument("--out", type=Path, required=True)
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--data", type=Path, help="Root with data, train_cache, val_cache")
    data.add_argument("--synthetic", action="store_true", help="Benchmark only")
    p.add_argument("--micro", type=int, default=3)
    p.add_argument("--recompute", type=int, default=0, help="Recompute the first N layers")
    p.add_argument("--attention", choices=("sdpa", "fa3"), default="sdpa")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", type=int, default=STEPS)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--keep-last", type=int, default=2, help="Rolling checkpoints, plus every 10000 steps. 0 keeps all.")
    p.add_argument("--benchmark", type=int, default=0, metavar="MEASURED_STEPS")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--no-overlap", action="store_true")
    p.add_argument("--separate-eden", action="store_true")
    p.add_argument("--standard-qdq", action="store_true")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--init-file", type=Path, help="Converted Megatron TP2 step-zero BF16 state dict")
    p.add_argument("--reference-100", action="store_true",
                   help="Portable step-zero initialization and audits of the first 100 real updates")
    p.add_argument("--smoke-cpu", action="store_true", help="Tiny synthetic model for CI, no 4B metrics")
    a = p.parse_args()
    if a.recipe == "qii":
        a.recipe = "quartet_ii"
    if a.qii_variant and a.recipe != "quartet_ii":
        p.error("--qii-variant requires --recipe qii or quartet_ii")
    if a.qii_variant and (a.separate_eden or a.standard_qdq):
        p.error("QII kernel toggles do not apply to CHON or Metis")
    return a


def barrier():
    if dist.is_initialized():
        dist.barrier()


def save(root, opt, signature, step, rank, keep):
    target = root / f"step-{step:06d}"
    tmp = root / f".pending-{step:06d}"
    tmp.mkdir(exist_ok=True)
    torch.save(opt.state(), tmp / f"rank-{rank}.pt")
    barrier()
    if not rank:
        (tmp / "state.json").write_text(json.dumps(dict(signature=signature, step=step)))
        tmp.rename(target)
        if keep:
            prune(root, signature, keep)
    barrier()


def prune(root, signature, keep):
    # Only prune our completed rolling checkpoints, never follow directory links.
    names = {"state.json", *(f"rank-{r}.pt" for r in range(signature["world"]))}
    rolling = []
    for path in sorted(root.glob("step-??????")):
        if path.is_symlink() or not path.is_dir():
            continue
        if {x.name for x in path.iterdir() if x.is_file() and not x.is_symlink()} != names:
            continue
        state = json.loads((path / "state.json").read_text())
        step = state.get("step", 0)
        if (state.get("signature") == signature and step % 10000 and step != STEPS
                and path.name == f"step-{step:06d}" and len(list(path.iterdir())) == len(names)):
            rolling.append(path)
    for path in rolling[:-keep]:
        old = path.rename(root / (".expired-" + path.name))
        for name in names:
            (old / name).unlink()
        old.rmdir()


def inputs(data, cfg, step, rank, world, micro, batch, synthetic=False):
    if synthetic:
        g = torch.Generator().manual_seed(42 + step*world + rank)
        return torch.randint(cfg.vocab, (batch//world, cfg.length+1), generator=g)
    return torch.cat([data.rows(step*batch + j, micro)
                      for j in range(rank*micro, batch, micro*world)]).pin_memory()


@torch.no_grad()
def evaluate(net, data, batch, micro, world, rank, device, audit=None):
    net.eval()
    total = torch.zeros((), device=device)
    count = 0
    for i in range(1 if data is None else 8):
        rows = inputs(data, net.config, i, rank, world, micro, batch, data is None)
        if audit:
            audit.samples("valid", i + 1, rows, micro)
        rows = rows.to(device)
        for block in rows.split(micro):
            total += net(block[:, :-1], block[:, 1:])
            count += 1
    if world > 1:
        dist.all_reduce(total)
    net.train()
    loss = total.item() / (count * world)
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite validation loss")
    return loss


def run(a):
    world, rank, local = [int(os.getenv(k, v)) for k, v in
                          (("WORLD_SIZE", "1"), ("RANK", "0"), ("LOCAL_RANK", "0"))]
    if a.reference_100:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    if a.init_file and not a.reference_100:
        raise ValueError("--init-file requires --reference-100")
    if a.reference_100 and (a.synthetic or a.benchmark or a.smoke_cpu or a.micro != 3):
        raise ValueError("Use real Qwen training data and MBS 3 for --reference-100")
    if a.smoke_cpu:
        if not a.synthetic or a.stop_after > 10 or a.benchmark:
            raise ValueError("CPU CI requires --synthetic --stop-after 1..10, no benchmarking")
        layers = 5 if getattr(a, "qii_variant", None) == "chon" else 2
        cfg, batch, device = Config(layers, 128, 256, 4, 2, 32, 512, 32), 4, torch.device("cpu")
    else:
        cfg, batch, device = Config(), BATCH, torch.device("cuda", local)
        if a.synthetic and not a.benchmark:
            raise ValueError("Real training requires the indexed Qwen dataset")
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 GPU required")
    if min(a.micro, a.save_every, a.stop_after) < 1 or a.stop_after > STEPS or batch % (world*a.micro):
        raise ValueError("Check save/stop steps and ensure WORLD_SIZE * micro divides global batch")
    if a.keep_last < 0 or a.benchmark < 0 or a.warmup < 0 or (a.benchmark and (a.resume or a.warmup+a.benchmark>STEPS)):
        raise ValueError("Use a fresh benchmark job with a valid step count")
    if world > 1:
        dist.init_process_group("gloo" if a.smoke_cpu else "nccl")
    if not a.smoke_cpu and a.attention == "sdpa":
        # Require a fast GQA implementation. Never silently materialize 4K x 4K attention.
        torch.backends.cuda.enable_math_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(True)
    os.environ["H200_QWEN_QDQ"] = "0" if a.standard_qdq else "1"
    os.environ["H200_PAIR_EDEN"] = "0" if a.separate_eden else "1"
    if not a.smoke_cpu:
        os.environ.setdefault("H200_ACCEL", "1")
    train, valid = (None, None) if a.synthetic else (IndexedWindows(a.data), IndexedWindows(a.data, True))
    accum = batch // (world*a.micro)
    end = a.warmup+a.benchmark if a.benchmark else a.stop_after
    signature = dict(architecture=vars(cfg), recipe=a.recipe, batch=batch, micro=a.micro,
                     world=world, seed=42, attention=a.attention, recompute=a.recompute,
                     steps=STEPS, standard_qdq=a.standard_qdq, separate_eden=a.separate_eden, overlap=not a.no_overlap,
                     data=[train.signature, valid.signature] if train else "synthetic",
                     accel=os.getenv("H200_ACCEL", "auto"), cache=not a.no_cache)
    variant = getattr(a, "qii_variant", None)
    qii = a.recipe == "quartet_ii" and not variant
    if variant:
        signature.update(qii_variant=variant, variant_version=2 if variant == "metis" else 1, cache=False,
                         forward_grid="hcp-9.09-last4-v" if variant == "chon" else "svd16-split-rtn-xw-sr-grad")
    if qii:
        signature["forward_grid"] = "1x16-4/6-XW"
    if a.reference_100:
        signature.update(init="megatron-tp2-step0-v1", rng_layout="global-micro-v1")
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        lock = (out / ".writer").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    barrier()
    checkpoints = sorted(out.glob("step-*/state.json"))
    log = out / "metrics.jsonl"
    if not a.resume and (checkpoints or log.exists()):
        raise FileExistsError("Use a fresh OUT or explicitly resume")
    start = 0
    if a.resume:
        if not checkpoints:
            raise FileNotFoundError("No complete checkpoint")
        state = json.loads(checkpoints[-1].read_text())
        if state["signature"] != signature:
            raise ValueError("Recipe, data, or run configuration differs from checkpoint")
        start = state["step"]
        if start >= end:
            raise ValueError("Stop step must follow the checkpoint")
    # No dropout. Inputs are indexed, and stochastic rounding is keyed by
    # global progress, replica, and projection, independent of the default RNG.
    torch.manual_seed(42)
    with torch.device(device):
        net = Qwen(a.recipe, a.attention, a.recompute, cfg)
        # Keep the FP32 trigonometric table. Only trainable weights are BF16.
        for param in net.parameters():
            param.data = param.data.bfloat16()
    if a.reference_100 and not a.resume and rank == 0:
        from .qwen_audit import initialize
        initialize(net, a.init_file or a.data / "qwen3-4b-step0.pt")
    if variant:
        from .recipes.qii_variants import install
        if a.reference_100 and not a.resume and rank == 0:
            from .qwen_audit import DIRECTORY, fingerprint
            if fingerprint(net) != json.loads((DIRECTORY / "canonical.json").read_text())["init"]:
                raise ValueError("Invalid source weights before variant initialization")
        install(net, variant, split=not a.resume and rank == 0)
    opt = ShardedAdam(net, world, rank, overlap=not a.no_overlap)
    if a.resume:
        shard = checkpoints[-1].parent / f"rank-{rank}.pt"
        opt.restore(torch.load(shard, map_location="cpu", mmap=True, weights_only=True))
    core.set_rounding_counter(start * accum * cfg.layers * 4)

    def record(event, **data):
        if rank == 0:
            line = json.dumps(dict(event=event, **data), allow_nan=False)
            print(line, flush=True)
            with log.open("a") as f:
                print(line, file=f)

    record("start", step=start, device="cpu" if a.smoke_cpu else torch.cuda.get_device_name(device),
           torch=str(torch.__version__), parameters=sum(p.numel() for p in net.parameters()),
           benchmark=a.benchmark, warmup=a.warmup if a.benchmark else 0, **signature)
    audit = None
    if a.reference_100:
        from .qwen_audit import Audit
        audit = Audit(net, opt, signature, record, start, rank, world)
    times = []
    cache = 8192 if qii and not a.no_cache and (accum > 1 or a.recompute) else 0
    with ThreadPoolExecutor(1) as pool:
        count = accum * cfg.layers * 4

        def prepare(i):
            block = inputs(train, cfg, i, rank, world, a.micro, batch, a.synthetic)
            signs = keys = None
            if qii:
                if a.reference_100:
                    keys = list(core.global_keys(i, rank, world, accum, cfg.layers * 4))
                signs = core.sign_batch(i * count, count, rank, pin=device.type == "cuda", keys=keys)
            return block, signs, keys

        def prefetch(i):
            return pool.submit(prepare, i)
        future = prefetch(start)
        barrier()
        for step in range(start+1, end+1):
            tick = time.perf_counter()
            if a.benchmark and step == a.warmup + 1:
                barrier()
                torch.cuda.synchronize()
                tick = window_start = time.perf_counter()
            rows, signs, keys = future.result()
            if audit and step <= 100:
                audit.begin(step, rows, a.micro, keys)
            rows = rows.to(device, non_blocking=True)
            bank = core.rotations(signs.to(device, non_blocking=True), keys) if signs is not None else nullcontext()
            if step < end or (a.benchmark and step < STEPS):
                future = prefetch(step)
            total = torch.zeros((), device=device)
            opt.begin()
            with weight_cache(cache), bank:
                for i, block in enumerate(rows.split(a.micro)):
                    if variant:
                        # Global microbatch identity survives changes in DP width and restart.
                        key = 42 + ((step - 1) * accum + i) * world + rank
                        if device.type == "cuda":
                            torch.cuda.manual_seed(key)
                        else:
                            torch.manual_seed(key)
                    if audit:
                        audit.capture = (step == 1 and i == 0 and rank == 0)
                    loss = net(block[:, :-1], block[:, 1:])
                    opt.backward(loss, i, accum)
                    if audit and audit.capture:
                        audit.finish_probe(loss, accum)
                    total += loss.detach()
            if qii and core._rounding_counter != step * accum * cfg.layers * 4:
                raise RuntimeError("Unexpected number of Quartet II backward calls")
            lr = lr_at(step-1)
            if audit and step <= 100:
                audit.before_update(step)
            grad = opt.step(lr)
            if audit and step <= 100:
                audit.after_update(step, grad)
            if world > 1:
                dist.all_reduce(total)
            value = total.item() / (world * accum)
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite training loss")
            window_end = time.perf_counter()
            elapsed = window_end - tick
            peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
            if world > 1:
                stats = torch.tensor([elapsed, peak], device=device, dtype=torch.float64)
                dist.all_reduce(stats, op=dist.ReduceOp.MAX)
                elapsed, peak = stats.tolist()
            if a.benchmark and step > a.warmup:
                times.append(elapsed)
            record("train", step=step, tokens=step*batch*cfg.length, loss=value, lr=lr, grad=grad.item(),
                   seconds=elapsed, tokens_per_second=batch*cfg.length/elapsed, peak_bytes=int(peak))
            if not a.benchmark:
                if step in EVAL or step == end:
                    score = evaluate(net, valid, batch, a.micro, world, rank, device, audit if step in (50, 100) else None)
                    record("validation", step=step, bf16_loss=score, samples=batch*(8 if valid else 1))
                if step % a.save_every == 0 or step == end:
                    save(out, opt, signature, step, rank, a.keep_last)
    if times:
        wall = torch.tensor(window_end-window_start, device=device, dtype=torch.float64)
        if world > 1:
            dist.all_reduce(wall, op=dist.ReduceOp.MAX)
        record("benchmark", measured=len(times), median_tokens_s=batch*cfg.length/statistics.median(times),
               window_tokens_s=batch*cfg.length*len(times)/wall.item(), peak_bytes=int(peak))


if __name__ == "__main__":
    try:
        run(arguments())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
