"""Test numerical parity before timing the FC1 weight and backward QDQ on one 910B."""
import argparse
from contextlib import contextmanager
import json
import os
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from . import ops
from h200.recipes import core


@contextmanager
def select(device, backend):
    # CPU runs validate the eager Ascend tensor math while using CPU storage.
    with patch.dict(os.environ, ASCEND_QDQ=backend, ASCEND_GRAPH="0", ASCEND_ACCEL="1"):
        if device.type == "cpu":
            with patch.object(ops, "accelerated", return_value=True):
                yield
        else:
            yield


def check(device, backend):
    rng = torch.Generator().manual_seed(625)
    cpu = torch.randn(80, 272, generator=rng)
    src = cpu.to(device)
    scale = src.abs().amax() / 2688
    byte = torch.arange(256, dtype=torch.uint8, device=device)
    levels = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    mid = (levels[:-1] + levels[1:]) * .5
    micro = torch.cat((mid, mid.nextafter(torch.zeros_like(mid)), mid.nextafter(torch.full_like(mid, 449)), levels)).to(device)
    edge = torch.tensor([0., .25, .75, 1.25, 1.75, 2.5, 3.5, 5., 6., 8.])
    edge = torch.cat((edge, edge.nextafter(torch.zeros_like(edge)), edge.nextafter(torch.full_like(edge, 9))))
    edge = torch.cat((edge, -edge)).to(device)
    noise = torch.rand(cpu.shape, generator=rng).to(device)
    with select(device, "reference"):
        reference = ops.tiled_weight(src, scale, None)
        expected_micro = ops.round_micro(micro)
        expected_byte = ops.e4m3_value(byte)
        expected_e2 = ops.levels(ops.codes(edge))
        search_args = (src.reshape(80, 17, 16), scale, scale * .99999994)
        searches = [ops.row_search(*search_args, r, z, record=True) for r, z in ((1, True), (3, False))]
        group = src.reshape(80, 17, 16)
        expected_rows = []
        for inherited in (False, True):
            for stochastic in (False, True):
                code, scales = ops.block_quantize(group, scale, 1, inherited,
                                                   noise.reshape_as(group) if stochastic else None)
                expected_rows.append((ops.levels(code) * scales).bfloat16().reshape_as(src))
    def exact(a, b):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    with select(device, backend):
        for expected, (r, z) in zip(searches, ((1, True), (3, False))):
            for a, b in zip(ops.row_search(*search_args, r, z, record=True), expected):
                exact(a, b)
        exact(ops.round_micro(micro), expected_micro)
        exact(ops.e4m3_value(byte), expected_byte)
        exact(ops.e4m3_value(byte.int()), expected_byte)
        exact(ops.round_e2(edge), expected_e2)
        value, plan = ops.tiled_weight(src, scale, None)
        exact(value, reference[0])
        exact(plan, reference[1])
        exact(ops.tiled_weight(src, scale, plan)[0], value)
        for i, (inherited, stochastic) in enumerate((h, s) for h in (False, True) for s in (False, True)):
            draw = noise if stochastic else None
            if backend == "triton":
                from .fused_qdq import row_values
                result = row_values(src, scale, inherited, draw)
            else:
                result = ops.row_values(group, scale, inherited, draw.reshape_as(group) if stochastic else None)
            exact(result.reshape_as(src), expected_rows[i])
    if device.type == "npu":
        for tile, stochastic in ((16, False), (1, False), (1, True)):
            results = []
            for mode in ("reference", backend):
                with select(device, mode):
                    torch.npu.manual_seed(8451)
                    tensor = core.quantize(src, tile=tile, stochastic=stochastic, metadata=False).value
                    results.append((tensor, torch.rand(64, device=device)))
            for a, b in zip(*results):
                exact(a, b)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "npu"), default="npu")
    p.add_argument("--backend", choices=("direct", "triton"), default="direct")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--repeat", type=int, default=5)
    args = p.parse_args()
    if args.repeat < 1:
        p.error("--repeat must be positive")
    device = torch.device(args.device)
    if args.device == "npu":
        import torch_npu
        print(torch.__version__, torch_npu.__version__, torch.npu.get_device_name(), flush=True)
    elif args.backend == "triton" or not args.check_only:
        p.error("CPU supports --check-only --backend direct")
    check(device, args.backend)
    print("PASS QDQ parity", args.backend, flush=True)
    if args.check_only:
        return
    weight = torch.randn((22016, 4096), device=device, dtype=torch.bfloat16)
    grad = torch.randn((2048, 22016), device=device, dtype=torch.bfloat16)
    scale = weight.abs().amax().float() / weight.new_tensor(2688., dtype=torch.float32)
    with select(device, "reference"):
        value, plan = ops.tiled_weight(weight, scale, None)
        del value
    full_code = torch.randint(0, 127, weight.shape, dtype=torch.uint8, device=device)
    full_int = full_code.int()
    cases = {"decode_90M_int32": lambda: ops.e4m3_value(full_int),
             "decode_90M_uint8": lambda: ops.e4m3_value(full_code),
             "decode_352k_uint8": lambda: ops.e4m3_value(plan),
             "weight_tile16_no_cache": lambda: core.quantize(weight, tile=16, metadata=False).value,
             "weight_tile16_record": lambda: ops.tiled_weight(weight, scale, None),
             "weight_tile16_hit": lambda: ops.tiled_weight(weight, scale, plan),
             "dY_row16_SR": lambda: core.quantize(grad, stochastic=True, metadata=False).value}
    for name, fn in cases.items():
        times = {"reference": [], args.backend: []}
        for i in range(args.repeat + 1):
            for mode in list(times)[::1 if i % 2 == 0 else -1]:
                with select(device, mode):
                    torch.npu.synchronize()
                    start = perf_counter()
                    result = fn()
                    torch.npu.synchronize()
                    elapsed = perf_counter() - start
                    del result
                if i:
                    times[mode].append(elapsed * 1000.)
        ms = {k: median(v) for k, v in times.items()}
        print(json.dumps(dict(case=name, median_ms=ms, speedup=ms["reference"]/ms[args.backend])), flush=True)


if __name__ == "__main__":
    main()
