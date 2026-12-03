"""Rank-local device-stream timings for the outermost quantization calls in one training step."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import wraps
import json
from unittest.mock import patch

import torch

from . import ops
from h200.recipes import core, tetrajet


@contextmanager
def profile(path, step):
    busy = ContextVar("inside_profiled_qdq", default=False)
    phase = {"name": "forward"}
    events = defaultdict(list)

    def wrap(fn):
        @wraps(fn)
        def measured(*args, **kwargs):
            if busy.get():
                return fn(*args, **kwargs)
            name = fn.__name__
            if fn is ops_original_tiled:
                name += "_miss" if args[2] is None else "_hit"
            if fn is original_quantize:
                name += f"_tile{kwargs.get('tile', 1)}_radius{kwargs.get('radius', 0)}"
                if kwargs.get("stochastic"):
                    name += "_SR"
            key = phase["name"] + "/" + name
            token = busy.set(True)
            start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record()
            try:
                return fn(*args, **kwargs)
            finally:
                end.record()
                events[key].append((start, end))
                busy.reset(token)
        return measured

    ops_original_tiled, original_quantize = ops.tiled_weight, core.quantize
    with ExitStack() as stack:
        for module, names in ((core, ("quantize", "_rotated_eden", "_te_rotated_operand", "split_sar")),
                              (ops, ("tiled_weight", "planned_projection", "shared_projection",
                                     "tetra_rotated_bf16", "tetra_mx_bf16")),
                              (tetrajet, ("_qdq", "_mxfp8", "_tetra_weights"))):
            for name in names:
                stack.enter_context(patch.object(module, name, wrap(getattr(module, name))))
        yield phase
    torch.npu.synchronize()
    rows = [dict(operation=key, calls=len(pairs), seconds=sum(a.elapsed_time(b) for a, b in pairs) / 1000.)
            for key, pairs in events.items()]
    path.write_text(json.dumps(dict(step=step, rank=0, operations=sorted(rows, key=lambda r: -r["seconds"])),
                               indent=2) + "\n")
