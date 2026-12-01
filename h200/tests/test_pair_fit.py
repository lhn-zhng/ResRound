"""Bit-for-bit regression for decoded outputs of the original nine-candidate pair fit."""
import unittest
from unittest.mock import patch

import torch

from h200.recipes.core import Quantized, quantize, shared_weights


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9,
                     "the fused pair fitter requires a Hopper or newer CUDA device")
class PairFitTests(unittest.TestCase):
    def test_matches_reference(self):
        from h200.recipes.pair_fit import fit_pairs
        generator = torch.Generator(device="cuda").manual_seed(591)
        ties = torch.tensor([0, -.25, .25, .75, -.75, 1.25, -1.75, 2.5,
                             -2.5, 3.5, -3.5, 5., -5., 6., -6., 0], device="cuda")
        random = torch.randn(384, 67, device="cuda", generator=generator).bfloat16().T
        with patch("h200.recipes.acceleration.enabled", return_value=False):
            for weights in (torch.zeros(1, 32, device="cuda"), ties.repeat(7, 4).bfloat16(), random):
                primary = quantize(weights, radius=3)
                inputs = [primary]
                if weights.shape[0] == 7:
                    # Fixed scales/primary codes expose exact ties and saturating ±7 neighbors.
                    codes = torch.tensor([0, -7, 7, 1, -1, 3, -3, 5], device="cuda", dtype=torch.int8)
                    codes = codes.repeat(weights.shape[0], weights.shape[1] // 8)
                    inputs.append(Quantized(primary.value, codes, torch.ones_like(primary.scale),
                                            primary.global_scale))
                for source in inputs:
                    ref = shared_weights(weights, source)
                    fast = fit_pairs(weights, source)
                    metadata = quantize(weights, radius=3, decode=False)
                    self.assertIsNone(metadata.value)
                    self.assertTrue(torch.equal(metadata.codes, primary.codes))
                    self.assertTrue(torch.equal(metadata.scale, primary.scale))
                    effective = fit_pairs(weights, source, effective_only=True)
                    self.assertTrue(torch.equal(effective.view(torch.int16), fast[2].view(torch.int16)))
                    for expected, actual in zip(ref, fast):
                        self.assertTrue(torch.equal(actual.view(torch.int16), expected.contiguous().view(torch.int16)),
                                        (weights.shape, (actual != expected).sum().item()))


if __name__ == "__main__":
    unittest.main()
