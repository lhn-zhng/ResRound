"""Compare the current and candidate NVFP4 wgrad operand on a 910B before timing 7B."""
import argparse
import json
import os
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from h200.recipes import core


def check_staging(device):
    from .staged_adamw import StagedAdamW
    torch.manual_seed(972)
    original = [torch.randn(n, device=device).requires_grad_() for n in (131072, 4096)]
    staged = [p.detach().clone().requires_grad_() for p in original]
    base = torch.optim.AdamW(original, foreach=True)
    candidate = StagedAdamW(staged, foreach=True)
    candidate.configure_staging(1)
    for _ in range(8):
        for p, q in zip(original, staged):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        base.step()
        candidate.step()
        for p, q in zip(original, staged):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
            for key, value in base.state[p].items():
                torch.testing.assert_close(value.cpu(), candidate.state[q][key].cpu(), rtol=0, atol=0)
    print("PASS staged AdamW: 8 updates", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    import torch_npu
    from . import fused_qdq
    torch.npu.matmul.allow_hf32 = False
    print(torch.__version__, torch_npu.__version__, torch.npu.get_device_name(), flush=True)
    device = torch.device("npu", torch.npu.current_device())
    check_staging(device)
    with patch.dict(os.environ, ASCEND_ACCEL="1", ASCEND_QDQ="triton", ASCEND_GRAPH="0"):
        for tokens, width in ((256, 259), (2048, 4096), (2048, 22016)):
            x = torch.randn(tokens, width, device=device, dtype=torch.bfloat16).T
            if tokens == 256:
                # Exercise zero groups, the exact butterfly and the wide-exponent repair.
                x[0, :16] = 0
                x[1:8, 0], x[1:8, 1] = 2.**-45, 2.**45
            matrix = core._te_rotation(device)
            expected = core._apply_rotation(x, matrix, torch.bfloat16)
            got = fused_qdq.rotate_transpose(x, matrix)
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
            torch.testing.assert_close(fused_qdq.absmax(got), expected.abs().amax().float(), rtol=0, atol=0)
            del expected, got
            for stochastic in (False, True):
                times = {"mm": [], "butterfly": []}
                for i in range(args.repeat + 1):
                    outputs = []
                    for mode in list(times)[::1 if i % 2 == 0 else -1]:
                        torch.npu.manual_seed(413 + i)
                        with patch.dict(os.environ, ASCEND_TE_RHT=mode):
                            torch.npu.synchronize()
                            start = perf_counter()
                            y = core._te_rotated_operand(x, matrix, stochastic)
                            torch.npu.synchronize()
                            if i:
                                times[mode].append((perf_counter() - start) * 1000.)
                            outputs.append((y, torch.rand(32, device=device)))
                    for a, b in zip(*outputs):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
                    del outputs, a, b, y
                ms = {k: median(v) for k, v in times.items()}
                print(json.dumps(dict(tokens=tokens, width=width, stochastic=stochastic, median_ms=ms,
                                      speedup=ms["mm"] / ms["butterfly"])), flush=True)


if __name__ == "__main__":
    main()
