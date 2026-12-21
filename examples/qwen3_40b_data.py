"""List, fetch or check the exact Qwen3-4B RefinedWeb export. Standard library only."""
import argparse
import hashlib
import json
import http.client
import time
import urllib.error
import urllib.request
from pathlib import Path
import shlex
import subprocess

SOURCE = "/workspace/respair_qwen3_4b_refinedweb_40b_20261217"
TRAIN = "train_cache/86335363bc1ed9e152061a0ab0dec3d8-GPTDataset-train-"
VALID = "val_cache/f75c1cb639affde59f694a3571309721-GPTDataset-valid-"
BIN = "data/refinedweb.bin"
# The binary has 256 independent checksums in the pinned ready.json.
FILES = {
    "data/ready.json": (47842, "7d390b9342d7b33905d309ba27758e19921f7ca3b9aafb2854228456f75310e1"),
    "data/refinedweb.idx": (1378811662, "3764945b961c78589ccf459d6782afccbfac3363dddab676ae6dd29bc8d73491"),
    TRAIN + "description.txt": (586, "7cca97513f2c33d2687af6279d6af06dd965d2c1c3c0bdf5bcb0d79c88a824b9"),
    TRAIN + "document_index.npy": (273004828, "519551d96f6d10642877af5ec6e0d19d8c5e29166c3379518f9203a7ddff55b7"),
    TRAIN + "sample_index.npy": (79216488, "44c8eb7214a308db5427f1f61c87e17c0f50f5c43ce851a65b6aed0b05ea60ce"),
    TRAIN + "shuffle_index.npy": (39608304, "46e42706006961ac82882dc4cc26a0734b4f385f89a5149f2856d414c9a226b1"),
    VALID + "description.txt": (583, "49e9458e90b396f9266ccb622941f336cac891d934751373b64d55dce3492455"),
    VALID + "document_index.npy": (2757752, "b60428768437c31b7317bf7ab960f74a0825a69e2cdf21ebb54c5b5c620630fd"),
    VALID + "sample_index.npy": (784536, "0a8ec4f019b9158c7b2e70ee8c4ab2b5a4d41a7700d234cdbc340c6b0934d236"),
    VALID + "shuffle_index.npy": (392328, "1123e86c8420c261cb8f3f761aba14a738240636384da64cdbbc221757b925a8"),
    BIN: (163841562632, None),
}

# Send only explicitly named ranges. No rsync, SFTP subsystem or remote staging file.
SEND = """
import json, os, shutil, sys
os.chdir(sys.argv[1])
jobs = json.loads(sys.argv[2])
for name, start, end in jobs:
    if os.stat(name).st_size != end:
        sys.exit('Unexpected source file size: ' + name)
print('QWEN40B', flush=True)
for name, start, end in jobs:
    with open(name, 'rb') as src:
        src.seek(start)
        shutil.copyfileobj(src, sys.stdout.buffer, length=4<<20)
"""


def check_hash(stream, size, expected, label):
    h = hashlib.sha256()
    while size:
        data = stream.read(min(8 << 20, size))
        if not data:
            raise EOFError(label)
        h.update(data)
        size -= len(data)
    if h.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch in {label}")


def check(root, full=False):
    for name, (size, digest) in FILES.items():
        path = root / name
        if path.stat().st_size != size:
            raise ValueError(f"Unexpected size for {path}")
        if digest:
            with path.open("rb") as src:
                check_hash(src, size, digest, path)
    print(f"{len(FILES)} sizes and {len(FILES)-1} metadata/index checksums match.", flush=True)
    if full:
        parts = json.loads((root / "data/ready.json").read_text())["parts"]
        with (root / BIN).open("rb") as src:
            for part in parts:
                check_hash(src, 4 * part["tokens"], part["sha256"], f"{BIN} part {part['idx']}")
            if src.read(1):
                raise ValueError("Unexpected trailing token data")
        print(f"All {len(parts)} token blocks match.")


def pull(root, source, host, port):
    jobs = []
    for name, (size, _) in FILES.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        if target.exists():
            if target.stat().st_size != size:
                raise ValueError(f"Different file exists at {target}. Use a new directory.")
            continue
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > size:
            raise ValueError(f"Unexpected partial file size for {partial}")
        jobs.append([name, offset, size])
    if not jobs:
        return
    print(f"Remaining transfer: {sum(end-start for _, start, end in jobs)/2**30:.2f} GiB", flush=True)
    command = ["python3", "-c", SEND, str(source), json.dumps(jobs)]
    if host:
        command = ["ssh", "-T", *(["-p", str(port)] if port else []), "--", host, shlex.join(command)]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        if proc.stdout.readline(64) != b"QWEN40B\n":
            raise RuntimeError("Cannot read the expected source export over this connection")
        for name, start, size in jobs:
            target = root / name
            partial = target.with_name(target.name + ".partial")
            print(name, start, "->", size, flush=True)
            with partial.open("ab") as dst:
                while start < size:
                    data = proc.stdout.read(min(4 << 20, size - start))
                    if not data:
                        raise EOFError("Interrupted. Rerun the same command to resume.")
                    dst.write(data)
                    start += len(data)
            partial.rename(target)
        if proc.stdout.read(1) or proc.wait():
            raise RuntimeError("Transfer failed. Verify the files before training.")


RELEASE = "https://github.com/lhn-zhng/ResRound/releases/download/qwen3-4b-refinedweb-40b-v1/"


def receive(url, out, size, digest):
    """Append one checked asset. Never retain bytes from a failed request."""
    start = out.tell()
    for attempt in range(6):
        try:
            h = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=150) as response:
                if response.status != 200 or not response.url.startswith("https://"):
                    raise ValueError("Unexpected release response")
                for data in iter(lambda: response.read(4 << 20), b""):
                    if out.tell() + len(data) > start + size:
                        raise ValueError("Oversized response")
                    out.write(data)
                    h.update(data)
            if out.tell() != start + size or h.hexdigest() != digest:
                raise ValueError("Checksum mismatch")
            out.flush()
            return
        except (OSError, http.client.HTTPException, ValueError) as exc:
            out.seek(start)
            out.truncate()
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 404:
                raise RuntimeError(f"Release asset unavailable. Check the published release at {RELEASE}") from exc
            if attempt == 5:
                raise
            time.sleep(2**attempt)


def github(root, base=RELEASE):
    """Fetch public assets sequentially, writing the token stream only once."""
    for name, (size, digest) in FILES.items():
        if name == BIN:
            continue
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if path.stat().st_size != size:
                raise ValueError(f"Unexpected file size for {path}")
            with path.open("rb") as src:
                check_hash(src, size, digest, path)
            continue
        tmp = path.with_name(path.name + ".github.partial")
        print(f"Downloading {name}", flush=True)
        with tmp.open("wb") as out:
            receive(base + path.name, out, size, digest)
        tmp.rename(path)
    dest = root / BIN
    if dest.exists():
        print("Existing token file left intact. Use --full to check all blocks.")
        return
    parts = json.loads((root / "data/ready.json").read_text())["parts"]
    tmp = dest.with_name(dest.name + ".github.partial")
    with tmp.open("r+b" if tmp.exists() else "x+b") as out:
        end = out.seek(0, 2)
        if end > FILES[BIN][0]:
            raise ValueError(f"Unexpected partial file size for {tmp}")
        out.seek(0)
        for i, part in enumerate(parts):
            asset = f"refinedweb.bin.part{i:03d}"
            n = part["tokens"] * 4
            if out.tell() + n <= end:
                check_hash(out, n, part["sha256"], asset)
                continue
            out.truncate()
            print(f"[{i+1}/{len(parts)}] {asset}", flush=True)
            receive(base + asset, out, n, part["sha256"])
        if out.tell() != FILES[BIN][0]:
            raise ValueError("Token count mismatch")
    tmp.rename(dest)
    print("Reconstructed and verified all token blocks.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("files", help="Print only the eleven relative paths")
    fetch = sub.add_parser("pull", help="Copy from a mounted directory or SSH host")
    fetch.add_argument("--source", default=SOURCE)
    fetch.add_argument("--host", help="SSH alias or user@hostname")
    fetch.add_argument("--port", type=int)
    public = sub.add_parser("github", help="Download published GitHub Release assets without credentials")
    for p in (fetch, public, sub.add_parser("check", help="Verify without copying")):
        p.add_argument("root", type=Path, help="Destination DATA_ROOT")
        p.add_argument("--full", action="store_true", help="Also read and hash all 256 token blocks")
    args = parser.parse_args()
    if args.action == "files":
        print(*FILES, sep="\n")
        return
    if args.action == "github":
        github(args.root)
    if args.action == "pull":
        if args.port and not args.host:
            parser.error("--port requires --host")
        pull(args.root, args.source, args.host, args.port)
    check(args.root, args.full)


if __name__ == "__main__":
    main()
