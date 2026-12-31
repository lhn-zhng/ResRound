"""Rank comparable completed 4B benchmark runs by end-to-end window throughput."""
import json
import math
from pathlib import Path
import sys


def summarize(root):
    found = {}
    reference = None
    for path in sorted(Path(root).glob("*/metrics.jsonl")):
        entries = [json.loads(line) for line in path.read_text().splitlines()]
        if not entries or entries[-1]["event"] != "benchmark":
            print(f"Skipped incomplete or non-benchmark run {path.parent.name}", file=sys.stderr)
            continue
        a, b = entries[0], entries[-1]
        key = [a[k] for k in ("world", "device", "architecture", "data", "batch", "benchmark",
                               "warmup", "torch", "seed", "accel", "parameters")]
        if reference is None:
            reference = key
        if key != reference or a["event"] != "start" or a["step"] or b["measured"] != a["benchmark"]:
            raise ValueError(f"Mixed jobs or incomplete window in {path}")
        if not math.isfinite(b["window_tokens_s"]) or b["window_tokens_s"] <= 0:
            raise ValueError(f"Invalid throughput in {path}")
        found.setdefault(a.get("qii_variant", a["recipe"]), []).append((a, b, path.parent.name))
    if not found:
        raise ValueError("No completed benchmark runs")
    best = {}
    for recipe, runs in sorted(found.items()):
        runs.sort(key=lambda r: -r[1]["window_tokens_s"])
        print(recipe, "  window tok/s   median tok/s   peak GiB   trial")
        for a, b, trial in runs:
            print(f"  {b['window_tokens_s']:16,.0f} {b['median_tokens_s']:14,.0f}"
                  f" {b['peak_bytes']/2**30:10.2f}   {trial}")
        a, b, trial = runs[0]
        best[recipe] = b["window_tokens_s"]
        opts = {"--separate-eden": a["separate_eden"], "--standard-qdq": a["standard_qdq"],
                "--no-overlap": not a["overlap"], "--no-cache": not a["cache"]}
        flags = " ".join(name for name, used in opts.items() if used)
        launch = "qii QII_VARIANT=" + recipe if a.get("qii_variant") else recipe
        print(f"Best measured  RECIPE={launch} MICRO_BATCH={a['micro']} ATTENTION={a['attention']}"
              f" RECOMPUTE={a['recompute']} bash examples/qwen3_qii_4b_40b_h200.sh {flags}")
    if {"bf16", "quartet_ii"} <= best.keys():
        print(f"Best Quartet II / best BF16   {best['quartet_ii']/best['bf16']:.4f}x")
    return best


if __name__ == "__main__":
    summarize(sys.argv[1])
