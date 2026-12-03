"""Compare two accumulated ZeRO updates against overlapping all-reduce on the target backend."""
import argparse
import copy
from contextlib import nullcontext
import os

import torch
import torch.distributed as dist
from torch.distributed.optim import ZeroRedundancyOptimizer

from . import RECIPES
from h200.model import CONFIGS, LanguageModel
from h200.recipes.core import set_rounding_counter
from h200.recipes.tetrajet import TetraLinear
from h200.train import GradientOwners, OverlapGradients, broadcast_model


def updates(model, device, *, use_owner):
    optimizer = ZeroRedundancyOptimizer(model.parameters(), optimizer_class=torch.optim.AdamW,
                                        lr=1e-4, foreach=device.type == "npu", parameters_as_bucket_view=True)
    owners = GradientOwners(model, optimizer.optim) if use_owner else None
    reducer = OverlapGradients(model, dist.get_world_size(), owners)
    rank = dist.get_rank()
    torch.manual_seed(191 + rank)
    if device.type == "npu":
        torch.npu.manual_seed(191 + rank)
    set_rounding_counter(0)
    traces = []
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        for micro in range(2):
            ids = (torch.arange(128, device=device) + 11 * rank + 7 * step + micro).view(1, -1)
            with reducer.final_microbatch() if micro == 1 else nullcontext():
                with torch.autocast(device.type, torch.bfloat16, cache_enabled=model.recipe != "bf16"):
                    loss = model(ids).float().square().sum() / 128
                (loss / 2).backward()
            traces.append(loss.detach())
        if owners:
            assert all((p.grad is not None) == (owner == rank) for p, owner in owners.owner.items())
            owners.clip()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    return torch.stack(traces), optimizer.optim.state_dict()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "npu"), default="npu")
    args = parser.parse_args()
    if args.device == "npu":
        import torch_npu
        device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
        torch.npu.set_device(device)
        torch.npu.matmul.allow_hf32 = False
    else:
        device = torch.device("cpu")
        torch.set_num_threads(1)
    dist.init_process_group("hccl" if device.type == "npu" else "gloo")
    try:
        if dist.get_world_size() < 2:
            raise ValueError("Launch with at least two processes")
        tolerance = dict(rtol=0, atol=0) if device.type == "cpu" and dist.get_world_size() == 2 else dict(rtol=.002, atol=1e-6)
        for recipe in RECIPES:
            torch.manual_seed(71)
            base = LanguageModel(CONFIGS["smoke"], recipe, projection_checkpoint_layers=1,
                                 split_checkpoint_layers=1).to(device)
            if recipe == "tetrajet_v2":
                for layer in base.modules():
                    if isinstance(layer, TetraLinear):
                        layer._ranking_phase = 2
                        layer.channel_order.copy_(layer.channel_order.flip(0))
            broadcast_model(base)
            candidate = copy.deepcopy(base)
            old, old_state = updates(base, device, use_owner=False)
            new, new_state = updates(candidate, device, use_owner=True)
            torch.testing.assert_close(new, old, **tolerance)
            torch.testing.assert_close(new_state, old_state, **tolerance)
            for a, b in zip(base.parameters(), candidate.parameters()):
                torch.testing.assert_close(a, b, **tolerance)
            if dist.get_rank() == 0:
                print(f"PASS {recipe}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
