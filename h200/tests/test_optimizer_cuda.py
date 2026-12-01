"""Check the fused CUDA AdamW arithmetic and optimizer state compatibility."""
from copy import deepcopy
import unittest

import torch

from h200.optimizer import AdamW


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9
                     and torch.__version__.split(".")[:2] == ["2", "8"],
                     "requires the offline PyTorch CUDA build on Hopper or newer")
class AdamWTests(unittest.TestCase):
    def test_scalar_adamw_and_cross_backend_resume(self):
        rng = torch.Generator(device="cuda").manual_seed(384)
        originals = [torch.nn.Parameter(torch.randn(n, device="cuda", generator=rng) * .01)
                     for n in (32771, 13)]
        copies = [torch.nn.Parameter(p.detach().clone()) for p in originals]

        def make(kind, params):
            return kind([{"params": [params[0]], "weight_decay": .1},
                         {"params": [params[1]], "weight_decay": 0.}],
                        lr=.0003, betas=(.9, .95), foreach=False)

        reference = make(torch.optim.AdamW, originals)
        actual = make(AdamW, copies)
        for step in (1, 2, 1000):
            if step == 2:
                actual = make(AdamW, copies)
                actual.load_state_dict(deepcopy(reference.state_dict()))
            if step == 1000:
                reference = make(torch.optim.AdamW, originals)
                reference.load_state_dict(deepcopy(actual.state_dict()))
            for reference_group, actual_group in zip(reference.param_groups, actual.param_groups, strict=True):
                reference_group["lr"] = actual_group["lr"] = .0003 / step**.5
            for original, copy in zip(originals, copies, strict=True):
                original.grad = torch.randn(original.shape, device="cuda", generator=rng) * 1.e-5
                original.grad[:3] *= 1.e-24
                copy.grad = original.grad.clone()
                if step == 1000:
                    reference.state[original]["step"].fill_(step - 1)
                    actual.state[copy]["step"].fill_(step - 1)
            reference.step()
            actual.step()
            for original, copy in zip(originals, copies, strict=True):
                self.assertTrue(torch.equal(original, copy))
                for field, value in reference.state[original].items():
                    self.assertTrue(torch.equal(value, actual.state[copy][field]), field)
