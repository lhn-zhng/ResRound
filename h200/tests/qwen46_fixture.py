"""Export or verify value-domain E2M1 codes and decoded block scales on synthetic inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from h200.recipes.qwen46 import encode

PATH = Path(__file__).parents[1] / "reference/qwen3_4b/forward46.json"


def native(x):
    from quartet2.quant import NVFP4QuantMode, quant_fp4
    q = quant_fp4(x, scale_override=1., mode=NVFP4QuantMode.FOUR_SIX)
    m, k = x.shape
    # Invert the hardware 128x4 swizzle.
    s = q.micro_scales.reshape(m//128, k//64, 32, 4, 4).permute(0, 3, 2, 1, 4)
    scales = s.reshape(m, k//16).float() * q.tensor_scale
    nibble = torch.stack((q.fp4 & 15, q.fp4 >> 4), -1).view(m, k)
    mag = (nibble & 7).to(torch.int8)
    return torch.where(nibble > 7, -mag, mag), scales


def digest(x):
    return hashlib.sha256(x.contiguous().cpu().numpy().tobytes()).hexdigest()


def run(export=None):
    rng = np.random.Generator(np.random.PCG64(42))
    result = {}
    for width in [2048, 2560, 4096, 9728]:
        value = rng.standard_normal((256, width), dtype=np.float32)
        value[0] = 0
        x = torch.from_numpy(value).bfloat16().cuda()
        y, c, s = encode(x, x.abs().max().float(), True)
        if export:
            nc, ns = native(x)
            print(width, "code mismatches", (nc != c).sum().item(),
                  "scale mismatches", (ns != s).sum().item())
            if not torch.equal(nc, c) or not torch.equal(ns, s):
                raise RuntimeError(f"4/6 native mismatch at width {width}")
        levels = x.new_tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], dtype=torch.float32)
        decoded = levels[c.long().abs()] * c.sign() * s.repeat_interleave(16, dim=1)
        torch.testing.assert_close(y, decoded.bfloat16(), atol=0., rtol=0.)
        result[str(width)] = dict(codes=digest(c), scales=digest(s))
    if export:
        Path(export).write_text(json.dumps(result, indent=2) + "\n")
    elif result != json.loads(PATH.read_text()):
        raise RuntimeError("4/6 mismatch vs. Blackwell fixture")
    print("4/6 codes and scales verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", help="Only on Blackwell with upstream quartet2 installed")
    run(parser.parse_args().export)
