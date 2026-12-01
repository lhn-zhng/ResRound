"""Fetch the locked CPython 3.11 Linux x86_64 wheels, verify PyPI SHA-256, resume per file."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import urllib.request
from pathlib import Path

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()

def rank(name):
    if not name.endswith(".whl"):
        return -1
    _, py, abi, platforms = name[:-4].rsplit("-", 3)
    if "cp311" in py.split(".") and abi in ("cp311", "abi3"):
        score = 30
    elif re.fullmatch(r"cp3[0-9]+", py) and abi == "abi3" and int(py[3:]) <= 11:
        score = 20
    elif ("py3" in py.split(".") or "py311" in py.split(".")) and abi == "none":
        score = 10
    else:
        return -1
    if platforms == "any":
        return score
    for tag in platforms.split("."):
        if tag in ("linux_x86_64", "manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64"):
            return score + 1
        if re.fullmatch(r"manylinux_2_[0-9]+_x86_64", tag) and int(tag.split("_")[2]) <= 28:
            return score + 1
    return -1

def fetch(item, directory):
    pkg, version = item.split("==")
    with urllib.request.urlopen(f"https://pypi.org/pypi/{pkg}/{version}/json", timeout=40) as response:
        options = json.load(response)["urls"]
    match = max(options, key=lambda f: rank(f["filename"]))
    if rank(match["filename"]) < 0:
        raise ValueError(f"Missing Linux CPython 3.11 wheel for {item}")
    target = directory / match["filename"]
    expected = match["digests"]["sha256"]
    if not target.exists() or sha(target) != expected:
        partial = target.with_suffix(".partial")
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "4",
                        "--connect-timeout", "20", "--continue-at", "-", "-o", str(partial), match["url"]], check=True)
        if sha(partial) != expected:
            raise ValueError(f"Invalid checksum: {target.name}. Remove its .partial file and retry.")
        os.replace(partial, target)
    print("verified", target.name, flush=True)
    return f"{expected}  {target.name}"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    pins = Path(__file__).with_name("requirements-linux-x86_64-py311.txt").read_text().splitlines()
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(lambda item: fetch(item, directory), [s for s in pins if s and not s.startswith("#")]))
    (directory / "SHA256SUMS").write_text("\n".join(sorted(rows)) + "\n")

if __name__ == "__main__":
    main()
