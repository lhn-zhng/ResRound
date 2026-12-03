"""Time the shared-weight preparation of one 7B output projection over four microbatches."""
import argparse
from statistics import median
from time import perf_counter

import torch

from . import ops


def measure(weight, peak, record, sync):
    choices = weight.new_empty((weight.size(0), weight.size(1) // 4), dtype=torch.uint8) if record else None
    sync()
    start = perf_counter()
    projected, _, scales = ops.planned_projection(weight, peak, None, True, False, True,
                                                  pairs=choices, record_pairs=record)
    sync()
    first = perf_counter() - start
    del projected
    replay_times = []
    for micro in range(4):
        if micro:
            projected, _, _ = ops.planned_projection(weight, peak, scales, True, False, True, pairs=choices)
            del projected
        sync()
        tick = perf_counter()
        _, effective, _ = ops.planned_projection(weight, peak, scales, True, True, pairs=choices)
        sync()
        replay_times.append(perf_counter() - tick)
    return effective, (first, median(replay_times), perf_counter() - start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "npu"), default="npu")
    args = p.parse_args()
    if args.device == "npu":
        import torch_npu
        sync = torch.npu.synchronize
    else:
        torch.set_num_threads(1)
        def sync():
            pass
    generator = torch.Generator().manual_seed(428)
    weight = (torch.randn(4096, 4096, generator=generator) * .02).bfloat16().to(args.device)
    peak = weight.abs().amax().float()
    timings = {False: [], True: []}
    for trial in range(4):
        outputs = {}
        for record in ((False, True) if trial % 2 == 0 else (True, False)):
            outputs[record], times = measure(weight, peak, record, sync)
            if trial:
                timings[record].append(times)
        torch.testing.assert_close(outputs[False], outputs[True], atol=0, rtol=0)
    for record, samples in timings.items():
        first, replay, total = map(median, zip(*samples))
        print(dict(device=args.device, cached_pairs=record, first_seconds=first,
                   replay_seconds=replay, four_microbatch_weight_seconds=total))
