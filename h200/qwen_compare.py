"""Compare portable Qwen3-4B verification traces. Only the standard library is required."""
import argparse
import gzip
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).parent / "reference/qwen3_4b"


def read(path):
    path = Path(path)
    if path.is_dir():
        path = path / "metrics.jsonl"
    events = {}
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as f:
        for line in f:
            row = json.loads(line)
            json.dumps(row, allow_nan=False)
            key = (row["event"], row.get("step", 0), row.get("split", ""))
            if key in events:
                raise ValueError(f"Duplicate {key}. Use a clean output directory.")
            events[key] = row
    return events


def get(events, name, step=0, split=""):
    key = (name, step, split)
    if key not in events:
        raise ValueError(f"Missing {key}")
    return events[key]


def require(ok, what):
    if not ok:
        raise ValueError(what)


def validate(events, steps=100):
    require(steps in (50, 100), "Expected 50 or 100 steps")
    ref = json.loads((ROOT / "canonical.json").read_text())
    cfg = get(events, "start")
    name = cfg["recipe"]
    require(name in ("bf16", "quartet_ii"), "Unexpected recipe")
    target = dict(parameters=4022468096, batch=192, micro=3, steps=50863, seed=42,
                  data=[ref["train_id"], ref["valid_id"]], benchmark=0, init="megatron-tp2-step0-v1",
                  rng_layout="global-micro-v1", accel="1",
                  architecture=dict(layers=36, width=2560, ff=9728, heads=32, groups=8,
                                    dim=128, vocab=151936, length=4096))
    variant = cfg.get("qii_variant")
    if variant is not None:
        require(name == "quartet_ii" and variant in ("metis", "chon"), "Invalid QII variant")
        name = variant
        target.update(variant_version=2 if name == "metis" else 1, cache=False,
                      forward_grid="hcp-9.09-last4-v" if name == "chon" else "svd16-split-rtn-xw-sr-grad")
        if name == "metis":
            # Separate Q/K/V/O and gate/up/down, each with rank-16 U, s and V.
            dims = [(4096, 2560), (1024, 2560), (1024, 2560), (2560, 4096),
                    (9728, 2560), (9728, 2560), (2560, 9728)]
            target["parameters"] += 36 * sum((a + b + 1) * 16 for a, b in dims)
    if name == "quartet_ii":
        target["forward_grid"] = "1x16-4/6-XW"
    for k, v in target.items():
        require(cfg.get(k) == v, f"Config mismatch {k}: expected {v}, got {cfg.get(k)}")
    require(cfg["world"] > 0 and 64 % cfg["world"] == 0, "Invalid world size")
    audit = get(events, "audit")
    require(audit["replicas"] == cfg["world"], "Incomplete replica audit")
    if variant:
        require(audit["source_sha256"] == ref["init"], "Original weights differ")
    if name != "metis":
        require(audit["sha256"] == ref["init"], "Initial parameters differ")
    require(audit["grid"] == (variant or ("bf16" if name == "bf16" else "quartet_ii_46"))
            and audit["projections"] == 144 and audit["embedding_tied"]
            and audit["clip"] == 1. and audit["rope_base"] == 1_000_000, "Model or grid mismatch")
    require(audit["groups"] == [dict(weight_decay=wd, betas=[.9, .95], eps=1.e-8)
                               for wd in (.1, 0.)], "Optimizer groups differ")
    for split in (["train", "valid"] + (["rounding"] if name == "quartet_ii" else [])):
        for i, sha in enumerate(ref[split][:steps], 1):
            require(get(events, "batch", i, split)["sha256"] == sha, f"{split} mismatch step {i}")
    for i in range(1, steps+1):
        t = get(events, "train", i)
        require(t["tokens"] == i * 786432 and t["lr"] == 3.e-4*(i-1)/1000,
                f"Schedule mismatch step {i}")
        require(t["grad"] > 0 and t["loss"] > 0, f"Invalid loss/gradient step {i}")
        u = get(events, "update", i)
        require((u["sampled_delta_norm"] == 0) == (i == 1), f"Unexpected update at {i}")
        require(u["clip_factor"] == min(1., 1./(t["grad"]+1.e-6)), f"Clip mismatch at {i}")
    require(get(events, "validation", steps)["samples"] == 1536, "Validation sample count differs")
    require(len(get(events, "probe", 1)["samples"]) == 32, "Incomplete first microbatch probe")
    for i in [1,2,10,50,51,52,99,100]:
        if i > steps:
            break
        require(set(get(events, "snapshot", i)["samples"]) ==
                {"master", "clipped_grad", "delta", "m", "v"}, f"Missing optimizer samples at {i}")
    if steps >= 52:
        require(get(events, "optimizer", 52)["world"] == cfg["world"], "Optimizer shard count")
    return name


def resume_check(full, replay):
    a, b = get(full, "start"), get(replay, "start", 50)
    for k in a:
        if k != "step":
            require(a[k] == b[k], f"Restart config mismatch {k}")
    for i in (51, 52):
        for split in ["train"] + (["rounding"] if a["recipe"] == "quartet_ii" and not a.get("qii_variant") else []):
            require(get(full, "batch", i, split) == get(replay, "batch", i, split), f"Restart {split} {i}")
        for k in ("loss", "grad", "lr", "tokens"):
            require(get(full, "train", i)[k] == get(replay, "train", i)[k], f"Restart {k} {i}")
        for kind in ("update", "snapshot"):
            require(get(full, kind, i) == get(replay, kind, i), f"Restart {kind} {i}")
    require(get(full, "optimizer", 52) == get(replay, "optimizer", 52),
            "FP32 master/Adam state mismatch at step 52")
    return "exact: steps 51-52 and all FP32 optimizer shards at step 52"


def stats(a, b):
    require(len(a) == len(b) and len(a) > 0, "Sample shape mismatch")
    norm = lambda x: math.sqrt(math.fsum(v*v for v in x))
    na, nb = norm(a), norm(b)
    delta = [x-y for x,y in zip(a,b)]
    return dict(exact_fraction=sum(x == y for x,y in zip(a,b))/len(a),
                abs_max=max(map(abs, delta)), relative_l2=norm(delta)/na if na else None,
                cosine=math.fsum(x*y for x,y in zip(a,b))/(na*nb) if na and nb else None)


def compare(ref, current, steps=100):
    require(validate(ref, steps) == validate(current, steps), "Recipe mismatch")
    report = {"config_differences": {}, "sample_errors": {}}
    for kind in ("start", "audit"):
        r, c = get(ref, kind), get(current, kind)
        for k in r:
            if r[k] != c.get(k):
                report["config_differences"][k] = [r[k], c.get(k)]
    curves = []
    for i in range(1, steps+1):
        r, c = get(ref, "train", i), get(current, "train", i)
        curves.append(dict(step=i, reference=r["loss"], current=c["loss"],
                           signed_loss_pct=100*(c["loss"]/r["loss"]-1),
                           grad_ref=r["grad"], grad=c["grad"],
                           update_ref=get(ref, "update", i)["sampled_delta_norm"],
                           update=get(current, "update", i)["sampled_delta_norm"]))
    report["steps"] = curves
    report["mean_abs_loss_pct"] = statistics.mean(abs(x["signed_loss_pct"]) for x in curves)
    report["max_abs_loss_pct"] = max(abs(x["signed_loss_pct"]) for x in curves)
    report["validation_pct"] = 100*(get(current,"validation",steps)["bf16_loss"] /
                                    get(ref,"validation",steps)["bf16_loss"]-1)
    for (kind, i, _), row in ref.items():
        if kind not in ("probe", "snapshot"):
            continue
        other = get(current, kind, i)
        for k,v in row["samples"].items():
            report["sample_errors"][f"{kind}/{i}/{k}"] = stats(v, other["samples"][k])
    report["step52_shard_hash_equal"] = (get(ref,"optimizer",52) == get(current,"optimizer",52)
                                          if steps >= 52 and get(ref,"start")["world"] == get(current,"start")["world"] else None)
    return report


def export(events, file, steps=100):
    """Strip local runtime measurements. No training samples or model files are exported."""
    validate(events, steps)
    with Path(file).open("wb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as gz:
        for (kind, i, _), row in events.items():
            if i <= steps:
                row = {k: v for k,v in row.items() if k not in ("seconds", "tokens_per_second", "peak_bytes")}
                gz.write((json.dumps(row, separators=(",",":"), allow_nan=False)+"\n").encode())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--replay", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--export", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--steps", choices=(50, 100), type=int, default=100)
    a = p.parse_args()
    if a.replay and a.steps < 100:
        p.error("Replay requires a full run through step 52")
    events = read(a.run)
    name = validate(events, a.steps)
    print("PASS: configuration, initialization, actual batches, schedule and audit coverage", name)
    if a.replay:
        print("Restart", resume_check(events, read(a.replay)))
    if a.export:
        export(events, a.export, a.steps)
    suffix = "-50" if a.steps == 50 else ""
    ref = a.reference or ROOT / (name + suffix + ".jsonl.gz")
    if ref.is_file() or a.reference:
        report = compare(read(ref), events, a.steps)
        target = a.report or (a.run if a.run.is_dir() else a.run.parent) / (name + "-comparison.json")
        target.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        print("Numerical review:", {k:v for k,v in report.items() if k not in ("steps","sample_errors")})
        print("Full report:", target)
    elif not a.export:
        print(f"STRUCTURAL ONLY: no numerical trace at {ref}. Re-run comparison when available.")


if __name__ == "__main__":
    main()
