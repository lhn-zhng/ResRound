#!/usr/bin/env python3
"""Recreate this project's Qwen3-4B step 0, with exact archive SHA-256.

Run once on a CPU host. Needs Python 3.9+ and a C++17 compiler. No PyTorch,
model files, network access, CUDA installation or GPU required.
"""
import argparse
import ctypes as C
import hashlib
import math
import json
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import tempfile
import time
import zlib

BASE = Path(__file__).resolve().parent
EXPECTED = "6c5d0bf8cab42663039f7d0e79d8c322d9ee8450b5baa117841e6aec4e0b0839"
PARAMETERS = "fa1b15aa96e61bf2e3c8ed19ce20a7f585fe28fe4b87ec4d5cdef21afc94da20"
SIZE = 8045023527
NUMEL = 4022468096
SEED = 42 + 2718
LANES = 188 * 1536
GROUP = 4 * LANES
SCALE = 0.02
SMALL = SCALE / math.sqrt(2 * 36)
FORMAT = b"Q3RPL01\x00"


def schedule():
    # Offsets count Philox4 calls per virtual CUDA thread. Original construction
    # order is proj, qkv, fc1, fc2, whereas state_dict serializes qkv first.
    def groups(n):
        return (n + GROUP - 1) // GROUP

    half_vocab = 75968 * 2560
    yield "embedding.weight", "rows", 0, half_vocab, SCALE
    yield "final", "ones", 0, 2560, 0
    base = groups(half_vocab)
    for layer in range(36):
        prefix = f"layers.{layer}."
        for tag, n in [("in_norm", 2560), ("q_norm", 128), ("k_norm", 128)]:
            yield prefix + tag, "ones", 0, n, 0
        proj, qkv = 2560 * 2048, 3072 * 2560
        first, second = 9728 * 2560, 2560 * 4864
        yield prefix + "qkv.weight", "rows", base + groups(proj), qkv, SCALE
        yield prefix + "proj.weight", "cols", base, proj, SMALL
        yield prefix + "post_norm", "ones", 0, 2560, 0
        base += groups(proj) + groups(qkv)
        yield prefix + "fc1.weight", "gate", base, first, SCALE
        base += groups(first)
        yield prefix + "fc2.weight", "cols", base, second, SMALL
        base += groups(second)
    if base != 1789:
        raise ValueError("Invalid tensor schedule")


class Cpu:
    def __init__(self, directory, threads):
        self.threads = threads
        out = Path(directory) / "replay.so"
        cmd = shlex.split(os.environ.get("CXX", "c++")) + [
            "-std=c++17",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-O3",
            "-pthread",
            "-fPIC",
            "-shared",
            str(BASE / "replay_cpu.cpp"),
            "-o",
            str(out),
        ]
        subprocess.run(cmd, check=True)
        self.lib = C.CDLL(str(out))
        self.fn = self.lib.fill_shard
        self.fn.argtypes = [C.c_void_p, C.c_uint, C.c_uint, C.c_uint, C.c_float, C.c_uint]
        self.fn.restype = C.c_int

    def __call__(self, n, rank, counter, scale):
        data = bytearray(2 * n)
        view = (C.c_ubyte * len(data)).from_buffer(data)
        if self.fn(view, n, SEED + rank, counter, scale, self.threads):
            raise RuntimeError("CPU generator failed")
        return data


def parts(spec, fill):
    name, mode, base, n, scale = spec
    if mode == "ones":
        yield bytearray(b"\x80\x3f") * n
    elif mode == "rows":
        for rank in range(2):
            for start in range(0, n, GROUP * 8):
                yield fill(min(n - start, GROUP * 8), rank, base + start // GROUP, scale)
    elif mode in ("gate", "cols"):
        # Alternating g0,g1,u0,u1 for FC1. For proj and FC2 concatenate
        # the two column slices within every logical output row.
        rows = 2 if mode == "gate" else 2560
        stride = 2 * n // rows
        out = bytearray(4 * n)
        for rank in range(2):
            buf = memoryview(fill(n, rank, base, scale))
            for i in range(rows):
                dst = (2 * i + rank) * stride
                out[dst : dst + stride] = buf[i * stride : (i + 1) * stride]
            del buf
        yield out
    else:
        raise ValueError(name)


class Extras:
    """Serialization frames and sparse differences from the CUDA math path."""

    def __init__(self, path, expected):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Wrong or corrupted replay.dat")
        self.data = zlib.decompress(raw)
        self.offset = 0
        if self.take(len(FORMAT)) != FORMAT:
            raise ValueError("Invalid file version")

    def take(self, n):
        start = self.offset
        self.offset += n
        if self.offset > len(self.data):
            raise ValueError("Truncated replay data")
        return self.data[start : self.offset]

    def block(self):
        (n,) = struct.unpack("<I", self.take(4))
        return self.take(n)

    def fix(self, buf):
        packed = self.block()
        if not packed:
            return 0
        size = len(packed) // 6
        values = bytearray(len(packed))
        for j in range(6):
            values[j::6] = packed[j * size : (j + 1) * size]
        x = memoryview(buf).cast("H")
        pos = 0
        for jump, xor in struct.iter_unpack("<IH", values):
            pos += jump
            x[pos] ^= xor
        return size


def replay(fill, extras, output):
    h = hashlib.sha256()
    size = total = count = fixes = 0

    def emit(b):
        nonlocal size
        h.update(b)
        if output is not None:
            output.write(b)
        size += len(b)

    for spec in schedule():
        emit(extras.block())
        tensor = hashlib.sha256()
        for b in parts(spec, fill):
            fixes += extras.fix(b)
            total += len(b) // 2
            tensor.update(b)
            emit(b)
            del b
        if tensor.digest() != extras.take(32):
            raise RuntimeError("Tensor checksum mismatch at " + spec[0])
        count += 1
        if count == 1 or count % 64 == 0:
            print(f"Checked {count}/290 tensors", flush=True)
    emit(extras.block())
    if (
        extras.offset != len(extras.data)
        or count != 290
        or total != NUMEL
        or size != SIZE
        or h.hexdigest() != EXPECTED
    ):
        raise RuntimeError("Final archive did not match original")
    print(f"Checked {count} tensors, {total:,} parameters, {fixes:,} corrections")
    print("SHA256", h.hexdigest())


EXTRAS_SHA = "b7a66de0fc94f31a2ba59ca5681c9d4d56c834152e2ae78b827643c570e3ab5f"


def verify_file(path):
    if path.stat().st_size != SIZE:
        raise ValueError(f"Wrong size for {path}. Expected {SIZE} bytes.")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(buf)
    if h.hexdigest() != EXPECTED:
        raise ValueError(f"Wrong file digest for {path}: {h.hexdigest()}")
    print("FILE OK", path, h.hexdigest())


def verify_run(path):
    """Verify only step zero. Later losses are evaluated by h200.qwen_compare."""
    if path.is_dir():
        path = path / "metrics.jsonl"
    rows = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.endswith("\n"):
                # A running job may still be writing the last line.
                break
            row = json.loads(line)
            key = row.get("event")
            if key in ("start", "audit") and row.get("step") == 0:
                if key in rows:
                    raise ValueError(f"Duplicate {key} in {path}. Check run directory.")
                rows[key] = row
    if rows.keys() != {"start", "audit"}:
        raise ValueError("Need start + audit at step 0 in a fresh run. Wait for the audit event.")
    start, audit = rows["start"], rows["audit"]
    world = start.get("world")
    if start.get("init") != "megatron-tp2-step0-v1" or not isinstance(world, int) or world <= 0:
        raise ValueError("Missing Megatron TP2 step-zero configuration")
    if audit.get("replicas") != world:
        raise ValueError("Missing replicas in step-zero audit")
    variant = start.get("qii_variant")
    if start.get("recipe") not in ("bf16", "quartet_ii") or variant not in (None, "metis", "chon"):
        raise ValueError("Unrecognized recipe for this reference")
    if variant and start["recipe"] != "quartet_ii":
        raise ValueError("Unexpected recipe for this variant")
    if variant and audit.get("source_sha256") != PARAMETERS:
        raise ValueError("Wrong parameter digest before variant initialization")
    if variant != "metis" and audit.get("sha256") != PARAMETERS:
        raise ValueError("Wrong parameter digest on the training replicas")
    if len(audit.get("sha256") or "") != 64:
        raise ValueError("Missing model digest")
    label = "SOURCE OK (before SVD)" if variant == "metis" else "PARAMETERS OK"
    print(label, variant or start.get("recipe"), f"{world} replicas", PARAMETERS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--output", type=Path, help="New .pt path (no overwrite)")
    dest.add_argument(
        "--check-only", action="store_true", help="Compute whole archive digest without saving"
    )
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))

    dest.add_argument(
        "--verify-file",
        type=Path,
        help="Hash an existing original-format .pt file without loading it",
    )
    dest.add_argument(
        "--verify-run", type=Path, help="Check step zero in a training directory or metrics.jsonl"
    )
    args = parser.parse_args()
    if args.verify_file:
        return verify_file(args.verify_file)
    if args.verify_run:
        return verify_run(args.verify_run)
    if sys.byteorder != "little" or not 1 <= args.threads <= 128:
        parser.error("Need a little-endian host and 1-128 threads")
    if args.output and not args.output.parent.is_dir():
        parser.error("Create the output directory first: " + str(args.output.parent))
    if args.output and (args.output.exists() or args.output.is_symlink()):
        parser.error("Refusing to overwrite " + str(args.output))
    start = time.monotonic()
    extras = Extras(BASE / "replay.dat", EXTRAS_SHA)
    with tempfile.TemporaryDirectory(prefix="qwen-step0-") as tmp:
        fill = Cpu(tmp, args.threads)
        if args.output:
            # Publish only after every tensor and the complete archive pass.
            stage = tempfile.NamedTemporaryFile(
                dir=args.output.parent, prefix=".stage-qwen-", delete=False
            )
            try:
                with stage as out:
                    replay(fill, extras, out)
                    out.flush()
                    os.fsync(out.fileno())
                os.link(stage.name, args.output)
            finally:
                os.unlink(stage.name)
            print("Ready", args.output)
        else:
            replay(fill, extras, None)
    print(f"{time.monotonic()-start:.1f} seconds", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Step-zero check failed: {exc}")
