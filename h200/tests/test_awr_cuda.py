"""AWR refresh, accumulation and optimizer-step parity on the CUDA training path."""
import os
import unittest
from unittest.mock import patch

import torch

from h200.recipes.baselines import _round_weight, after_optimizer_step, make_linear
from h200.recipes.core import quantize


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9,
                     "requires Hopper or newer CUDA GPU")
class AwrCudaTests(unittest.TestCase):
    def test_refinement(self):
        torch.manual_seed(7)
        for samples, rows, width in ((37, 129, 256), (1030, 253, 384), (1024, 128, 1024)):
            w = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
            w[0].zero_()
            w[1, ::2] = -0.
            x = torch.randn(samples, width, device="cuda", dtype=torch.bfloat16)
            x[:, :16] = 0
            for payload in (None, quantize(x)):
                with self.subTest(samples=samples, rows=rows, width=width, payload=payload is not None):
                    with patch.dict(os.environ, H200_ACCEL="0"):
                        eager = _round_weight(w, x, payload)
                    with patch.dict(os.environ, H200_ACCEL="1"):
                        fused = _round_weight(w, x, payload)
                    torch.testing.assert_close(eager.view(torch.int16), fused.view(torch.int16),
                                               rtol=0, atol=0)

    def trajectory(self, mode, recipe, resume=False):
        with patch.dict(os.environ, H200_ACCEL=mode):
            torch.manual_seed(598)
            with torch.device("cuda"):
                layer = make_linear(256, 384, True, recipe, "fc1")
            opt = torch.optim.AdamW(layer.parameters(), foreach=False)
            history = []
            for step in range(2):
                opt.zero_grad(set_to_none=True)
                for _ in range(2):
                    x = torch.randn(3, 64, 256, device="cuda", requires_grad=True)
                    with torch.autocast("cuda", torch.bfloat16):
                        y = layer(x)
                    y.float().square().mean().backward()
                    history.extend(v.detach().cpu().view(torch.uint8)
                                   for v in (y, x.grad, layer.cache, layer.weight.grad, layer.bias.grad))
                opt.step()
                after_optimizer_step(layer, opt, step + 1)
                if resume and step == 0:
                    # Training checkpoints live on optimizer boundaries. The next
                    # forward must derive a new payload from its own activations.
                    saved = layer.state_dict(), opt.state_dict()
                    cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
                    with torch.device("cuda"):
                        layer = make_linear(256, 384, True, recipe, "fc1")
                    opt = torch.optim.AdamW(layer.parameters(), foreach=False)
                    layer.load_state_dict(saved[0])
                    opt.load_state_dict(saved[1])
                    torch.set_rng_state(cpu_rng)
                    torch.cuda.set_rng_state(gpu_rng)
            history.extend(v.detach().cpu().view(torch.uint8) for v in layer.parameters())
            history.extend((torch.get_rng_state(), torch.cuda.get_rng_state()))
            return history

    def test_optimizer_and_rounding(self):
        for recipe in ("awr", "sar_awr"):
            with self.subTest(recipe=recipe):
                ref = self.trajectory("0", recipe)
                fused = self.trajectory("1", recipe)
                resumed = self.trajectory("1", recipe, resume=True)
                for a, b, c in zip(ref, fused, resumed):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                    torch.testing.assert_close(b, c, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
