"""Read the original 4B sample order directly, with no training-framework dependency."""
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import torch


class IndexedWindows:
    """Each row is 4096 input tokens plus the first label beyond the window."""

    def __init__(self, root, valid=False):
        root = Path(root)
        prefix = root / "data/refinedweb"
        cache = root / ("val_cache" if valid else "train_cache")
        split = "valid" if valid else "train"
        self.count = 1536 if valid else 50863 * 192
        self.length = 4096
        info = (root / "data/ready.json").read_bytes()
        meta = json.loads(info)
        if (meta["tokenizer_sha256"] != "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
                or meta["eod"] != 151643 or meta["split"] != "99,1,0"):
            raise ValueError("Expected the Qwen3 RefinedWeb export, EOD 151643, split 99,1,0")
        desc = []
        for path in cache.glob(f"*-GPTDataset-{split}-description.txt"):
            spec = json.loads(path.read_text())
            if (spec["sequence_length"], spec["num_samples"], spec["random_seed"], spec["split"],
                    spec["index_split"]) == (4096, self.count, 42, "99,1,0", split):
                desc.append(path)
        if len(desc) != 1:
            raise ValueError(f"Need one matching {split} index set in {cache}, found {desc}")
        desc = desc[0]
        self.signature = hashlib.sha256(info + desc.read_bytes()).hexdigest()
        def index(name):
            return np.load(str(desc).removesuffix("description.txt") + name + "_index.npy",
                           mmap_mode="r", allow_pickle=False)
        self.shuffle, self.docs, self.bounds = map(index, ("shuffle", "document", "sample"))
        idx = prefix.with_suffix(".idx")
        with idx.open("rb") as f:
            magic, version, dtype, n, nd = struct.unpack("<9sQBQQ", f.read(34))
        if (magic, version, dtype, n, nd) != (b"MMIDIDX\0\0", 1, 4, meta["docs"], meta["docs"] + 1):
            raise ValueError("Expected one int32 sequence per document")
        self.lengths = np.memmap(idx, "<i4", "r", offset=34, shape=(n,))
        self.ptr = np.memmap(idx, "<i8", "r", offset=34 + n * 4, shape=(n,))
        self.tokens = np.memmap(prefix.with_suffix(".bin"), "<i4", "r")
        if (len(self.tokens) != meta["total"] or len(self.shuffle) < self.count or
                len(self.bounds) <= self.count or self.bounds.shape[1] != 2):
            raise ValueError("Incomplete RefinedWeb data or indices")

    def rows(self, start, count):
        if start < 0 or count < 1 or start + count > self.count:
            raise IndexError((start, count, self.count))
        ids = self.shuffle[start:start+count].astype(np.int64)
        lo, hi = self.bounds[ids], self.bounds[ids + 1]
        out = np.empty((count, self.length + 1), dtype=np.int64)
        for row, (first, left), (last, right) in zip(out, lo, hi):
            docs = self.docs[first:last+1]
            offsets = self.ptr[docs] // 4
            if first == last:
                row[:] = self.tokens[offsets[0]+left:offsets[0]+right+1]
            else:
                ends = offsets[:-1] + self.lengths[docs[:-1]]
                cursor = 0
                for i, begin in enumerate(offsets):
                    end = ends[i] if i < len(ends) else begin + right + 1
                    begin += int(left) if i == 0 else 0
                    row[cursor:cursor+end-begin] = self.tokens[begin:end]
                    cursor += end - begin
                if cursor != len(row):
                    raise ValueError("Sample size disagrees with its document offsets")
        if out.min() < 0 or out.max() >= 151936:
            raise ValueError("Token out of range")
        return torch.from_numpy(out)


def check(root):
    # Reference TP2 / DP4 recorded eight microbatches of six per replica.
    expected = ("d7d58547c9e4abf8cce85ecffed3da5eb21be99d967e7dce83620d9249500c8c",
                "a74610b9d91b082808971ef5291367e8da4936caf7c45f4311f732d07b1f7c6f")
    for valid in (False, True):
        stream = IndexedWindows(root, valid)
        digest = hashlib.sha256()
        for step in (range(8) if valid else (0, 99)):
            batch = stream.rows(step * 192, 192)[:, :-1].reshape(8, 4, 6, 4096)
            for r in range(4):
                part = batch[:, r].contiguous().numpy().tobytes()
                digest.update(hashlib.sha256(part).hexdigest().encode())
        if digest.hexdigest() != expected[valid]:
            raise ValueError("Input token order differs from reference")
        print("Matched all 1536 validation inputs" if valid else "Matched train steps 1 and 100")


if __name__ == "__main__":
    import sys
    check(sys.argv[1])
