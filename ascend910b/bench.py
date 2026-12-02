"""Paired full training steps on identical, deterministic data. Run once on each node."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from . import RECIPES


def summarize(path, warmup):
    rows = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
    timed = [r for r in rows if r["event"] == "train" and r["step"] > warmup]
    return dict(steps=len(timed), seconds=median(r["step_seconds"] for r in timed),
                tokens_s=median(r["tokens_per_second"] for r in timed),
                peak_gib=max(r["peak_bytes"] for r in timed)/2**30, final_loss=timed[-1]["loss"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", choices=["smoke", "345m", "1p24b", "7b"], default="smoke")
    p.add_argument("--recipes", nargs="+", choices=RECIPES, default=RECIPES)
    p.add_argument("--modes", nargs="+", choices=["reference", "fast", "graph"], default=["reference", "fast"])
    p.add_argument("--tetra-phase", choices=("initial", "frozen"), default="initial")
    p.add_argument("--grad-sync", choices=("ddp", "inplace", "overlap"), default="ddp")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--measure", type=int, default=10)
    p.add_argument("--micro-batch", type=int, default=1)
    p.add_argument("--global-batch", type=int, required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--weight-cache-mib", type=int, default=512)
    p.add_argument("--recompute-layers", type=int)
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
                       ASCEND_GRAPH=str(int(mode == "graph")), PYTHON=sys.executable)
            n = args.warmup + args.measure
            cmd = ["bash", str(root/"ascend910b/launch.sh"), "--model", args.model, "--recipe", recipe,
                   "--out", str(case), "--benchmark-only", "--steps", str(max(4000, n)), "--stop-after", str(n),
                   "--micro-batch", str(args.micro_batch), "--global-batch", str(args.global_batch),
                   "--weight-cache-mib", str(args.weight_cache_mib if mode != "reference" else 0)]
            cmd.extend(["--grad-sync", args.grad_sync])
            if args.tetra_phase == "frozen" and recipe == "tetrajet_v2":
                cmd.append("--benchmark-frozen-tetra")
            cmd.extend(["--data", str(args.data.resolve())] if args.data else ["--synthetic"])
            if args.recompute_layers is not None:
                cmd.extend(["--recompute-layers", str(args.recompute_layers)])
            subprocess.run(cmd, env=env, cwd=root, check=True)
            if rank == 0:
                group = results.setdefault(recipe, {})
                group[mode] = summarize(case, args.warmup)
                if "reference" in group:
                    for row in group.values():
                        row["speedup_vs_reference"] = group["reference"]["seconds"] / row["seconds"]
                (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
                print(recipe, mode, group[mode], flush=True)


if __name__ == "__main__":
    main()
