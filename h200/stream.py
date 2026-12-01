"""Deterministic disjoint next-token windows for data-parallel ranks."""
import math
import random
from pathlib import Path

import numpy as np
import torch

class Windows:
    def __init__(self, path, length, vocab, seed):
        self.path, self.length, self.vocab, self.seed = path, length, vocab, seed
        self.tokens = None
        if path is not None:
            path = Path(path)
            if path.stat().st_size % 4:
                raise ValueError(f"{path}: expected little-endian uint32 tokens")
            self.tokens = np.memmap(path, dtype="<u4", mode="r")
            self.count = (len(self.tokens) - 1) // length
            if self.count < 1:
                raise ValueError(f"{path}: at least {length + 1} tokens needed")

    def batch(self, start, batch_size, device):
        rows = []
        for i in range(start, start + batch_size):
            if self.tokens is None:
                gen = torch.Generator().manual_seed((self.seed + i) % (2**63))
                rows.append(torch.randint(self.vocab, (self.length + 1,), generator=gen))
            else:
                epoch, slot = divmod(i, self.count)
                rng = random.Random(self.seed + epoch)
                stride = rng.randrange(1, self.count + 1)
                while math.gcd(stride, self.count) != 1:
                    stride = stride % self.count + 1
                offset = ((stride * slot + rng.randrange(self.count)) % self.count) * self.length
                row = torch.from_numpy(self.tokens[offset:offset + self.length + 1].astype(np.int64))
                if int(row.max()) >= self.vocab:
                    raise ValueError(f"{self.path}: token ID exceeds configured model vocabulary")
                rows.append(row)
        full = torch.stack(rows).to(device)
        return full[:, :-1].contiguous(), full[:, 1:].contiguous()
