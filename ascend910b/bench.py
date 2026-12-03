"""Paired full training steps on identical, deterministic data. Run once on each node."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from . import RECIPES


def summarize(path, warmup, last):
    rows = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
    timed = [r for r in rows if r["event"] == "train" and warmup < r["step"] <= last]
    phases = {key: median(row[key] for row in timed) for key in ("forward_seconds", "backward_seconds")
              if key in timed[0]}
    return dict(**phases, steps=len(timed), seconds=median(r["step_seconds"] for r in timed),
                tokens_s=median(r["tokens_per_second"] for r in timed),
                peak_gib=max(r["peak_bytes"] for r in timed)/2**30, final_loss=timed[-1]["loss"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", choices=["smoke", "345m", "1p24b", "7b"], default="smoke")
    p.add_argument("--recipes", nargs="+", choices=RECIPES, default=RECIPES)
    p.add_argument("--modes", nargs="+", choices=["reference", "previous", "e915879", "9a04f7c", "50cdb3c", "fast", "triton", "graph"], default=["reference", "fast"])
    p.add_argument("--tetra-phase", choices=("initial", "frozen"), default="initial")
    p.add_argument("--grad-sync", choices=("ddp", "inplace", "overlap"), default="ddp")
    p.add_argument("--fast-grad-sync", choices=("ddp", "inplace", "overlap", "owner"),
                   help="override gradient synchronization for fast/graph modes only")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--measure", type=int, default=10)
    p.add_argument("--micro-batch", type=int, default=1)
    p.add_argument("--global-batch", type=int, required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--weight-cache-mib", type=int, default=512)
    p.add_argument("--stage-adam-mib", type=int, default=0)
    p.add_argument("--te-rht", choices=("mm", "butterfly"), default="mm")
    p.add_argument("--recompute-layers", type=int)
    p.add_argument("--projection-checkpoint-layers", type=int)
    p.add_argument("--split-checkpoint-layers", type=int)
    p.add_argument("--host-qkv-cache-mib", type=int, default=0)
    p.add_argument("--host-pair-cache-mib", type=int, default=0)
    p.add_argument("--host-fc1-cache-mib", type=int, default=0)
    p.add_argument("--phase-timing", action="store_true", help="record forward and backward device events")
    p.add_argument("--trace-memory", action="store_true")
    p.add_argument("--profile-qdq", action="store_true",
                   help="profile quantization on rank 0 in one extra step after timing")
    args = p.parse_args()
    if args.warmup < 1 or args.measure < 1:
        p.error("warmup and measure must be positive")
    rank = int(os.environ.get("NODE_RANK", os.environ.get("SLURM_NODEID", "0")))
    root = Path(__file__).resolve().parents[1]
    out = args.out.resolve()
    results = {}
    for recipe in args.recipes:
        for mode in args.modes:
            case = out / recipe / mode
            env = dict(os.environ, ASCEND_ACCEL=str(int(mode != "reference")),
                       ASCEND_GRAPH=str(int(mode == "graph")), ASCEND_REPLAY_OPT=str(int(mode in ("e915879", "9a04f7c", "50cdb3c", "fast", "triton", "graph"))),
                       ASCEND_STEP_OPT=str(int(mode in ("9a04f7c", "50cdb3c", "fast", "triton", "graph"))),
                       ASCEND_BACKWARD_OPT=str(int(mode in ("50cdb3c", "fast", "triton", "graph"))),
                       ASCEND_TE_RHT=args.te_rht if mode == "triton" else "mm",
                       ASCEND_QDQ=({"fast": "direct", "triton": "triton"}.get(mode, "reference")),
                       ASCEND_PHASE_TIMING=str(int(args.phase_timing)), PYTHON=sys.executable)
            n = args.warmup + args.measure
            env["ASCEND_QDQ_PROFILE_STEP"] = str(n + 1 if args.profile_qdq else 0)
            stop = n + int(args.profile_qdq)
            cmd = ["bash", str(root/"ascend910b/launch.sh"), "--model", args.model, "--recipe", recipe,
                   "--out", str(case), "--benchmark-only", "--steps", str(max(4000, stop)), "--stop-after", str(stop),
                   "--micro-batch", str(args.micro_batch), "--global-batch", str(args.global_batch),
                   "--stage-adam-mib", str(args.stage_adam_mib),
                   "--weight-cache-mib", str(args.weight_cache_mib if mode != "reference" else 0)]
            cmd.extend(["--grad-sync", (args.fast_grad_sync or args.grad_sync) if mode in ("fast", "triton", "graph") else args.grad_sync])
            if args.trace_memory:
                cmd.append("--trace-memory")
            if args.projection_checkpoint_layers is not None and mode in ("e915879", "9a04f7c", "50cdb3c", "fast", "triton", "graph"):
                cmd.extend(["--projection-checkpoint-layers", str(args.projection_checkpoint_layers)])
            if mode not in ("50cdb3c", "fast", "triton", "graph"):
                cmd.extend(["--split-checkpoint-layers", "0"])
            elif args.split_checkpoint_layers is not None:
                cmd.extend(["--split-checkpoint-layers", str(args.split_checkpoint_layers)])
            if args.host_qkv_cache_mib and mode in ("50cdb3c", "fast", "triton", "graph"):
                cmd.extend(["--host-qkv-cache-mib", str(args.host_qkv_cache_mib)])
            if args.host_pair_cache_mib and recipe == "shared_residual" and mode in ("9a04f7c", "50cdb3c", "fast", "triton", "graph"):
                cmd.extend(["--host-pair-cache-mib", str(args.host_pair_cache_mib)])
            if args.host_fc1_cache_mib and mode in ("9a04f7c", "50cdb3c", "fast", "triton", "graph"):
                cmd.extend(["--host-fc1-cache-mib", str(args.host_fc1_cache_mib)])
            if args.tetra_phase == "frozen" and recipe == "tetrajet_v2":
                cmd.append("--benchmark-frozen-tetra")
            cmd.extend(["--data", str(args.data.resolve())] if args.data else ["--synthetic"])
            if args.recompute_layers is not None:
                cmd.extend(["--recompute-layers", str(args.recompute_layers)])
            subprocess.run(cmd, env=env, cwd=root, check=True)
            if rank == 0:
                group = results.setdefault(recipe, {})
                group[mode] = summarize(case, args.warmup, n)
                for baseline in ("reference", "previous", "e915879", "9a04f7c", "50cdb3c"):
                    if baseline in group:
                        for row in group.values():
                            row["speedup_vs_" + baseline] = group[baseline]["seconds"] / row["seconds"]
                (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
                print(recipe, mode, group[mode], flush=True)


if __name__ == "__main__":
    main()
