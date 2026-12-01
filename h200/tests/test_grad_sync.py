"""Check accumulation and replica initialization against DDP on two CPU ranks."""
from contextlib import nullcontext
from pathlib import Path
import tempfile
import unittest

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from h200.train import OverlapGradients, average_gradients_inplace, broadcast_model


def compare_gradients(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        torch.manual_seed(770 + rank)
        model = torch.nn.Linear(8, 4)
        model.register_buffer("tag", torch.tensor(rank))
        broadcast_model(model)
        assert model.tag.item() == 0
        reference = DistributedDataParallel(torch.nn.Linear(8, 4))
        reference.module.load_state_dict(model.state_dict(), strict=False)
        overlapping = torch.nn.Linear(8, 4)
        overlapping.load_state_dict(model.state_dict(), strict=False)
        reducer = OverlapGradients(overlapping, 2)
        for index in range(3):
            x = torch.randn(3, 8)
            (model(x).square().mean() / 3).backward()
            with reducer.final_microbatch() if index == 2 else nullcontext():
                (overlapping(x).square().mean() / 3).backward()
            with reference.no_sync() if index < 2 else nullcontext():
                (reference(x).square().mean() / 3).backward()
        average_gradients_inplace(model, 2)
        for p, actual, expected in zip(model.parameters(), overlapping.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p.grad, expected.grad, atol=0., rtol=0.)
            torch.testing.assert_close(actual.grad, expected.grad, atol=0., rtol=0.)
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "requires Gloo")
class InplaceGradSyncTests(unittest.TestCase):
    def test_average_after_microbatch_accumulation(self):
        with tempfile.TemporaryDirectory() as tmp:
            rendezvous = (Path(tmp) / "rendezvous").as_uri()
            torch.multiprocessing.spawn(compare_gradients, args=(rendezvous,), nprocs=2, join=True)
