"""Check fused CUDA quantization, scale search and RNG against the eager path."""
import unittest
from unittest.mock import patch

import torch

from h200.recipes.core import quantize


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9,
                     "requires Hopper or newer CUDA GPU")
class CudaQuantizeTests(unittest.TestCase):
    def compare(self, x, **options):
        initial_rng = torch.cuda.get_rng_state()
        with patch("h200.recipes.acceleration.enabled", return_value=False):
            reference = quantize(x, **options)
        reference_rng = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(initial_rng)
        with patch("h200.recipes.acceleration.enabled", return_value=True):
            actual = quantize(x, **options)
        self.assertTrue(torch.equal(torch.cuda.get_rng_state(), reference_rng))
        for name in ("value", "codes", "scale", "global_scale"):
            left, right = getattr(actual, name), getattr(reference, name)
            torch.testing.assert_close(left, right, atol=0, rtol=0, equal_nan=True)
            self.assertEqual(left.stride(), right.stride(), name)

    def test_scale_search_and_padded_shapes(self):
        torch.manual_seed(245)
        samples = (torch.randn(67, 96, device="cuda", dtype=torch.bfloat16),
                   torch.randn(67, 83, device="cuda", dtype=torch.bfloat16),
                   torch.randn(128, 95, device="cuda").T)
        for x in samples:
            for options in ({}, {"tile": 16}, {"radius": 1, "protect_zero": True},
                            {"radius": 3}, {"four_six": True}, {"stochastic": True},
                            {"radius": 3, "amax": x.abs().amax() * 2},
                            {"global_scale": (x.abs().amax().double() / 2688).float()}):
                with self.subTest(shape=x.shape, options=tuple(options)):
                    self.compare(x, **options)

    def test_stochastic_rounding_preserves_rng_across_chunks(self):
        torch.manual_seed(110)
        for x in (torch.randn(2057, 4096, device="cuda", dtype=torch.bfloat16),
                  torch.randn(1024, 257, device="cuda", dtype=torch.bfloat16).T):
            self.compare(x, stochastic=True)

    def test_scale_choice_at_reduction_tie(self):
        # A synthetic group whose winning scale changes under a different FP32 sum tree.
        block = torch.tensor([.94140625, -1.1875, -1.4453125, -1.65625, .369140625, -.62109375,
                              -.369140625, .380859375, .458984375, -.5390625, 1.3046875,
                              -.51171875, .044677734375, .2265625, .154296875, -.361328125],
                             device="cuda", dtype=torch.bfloat16).view(1, 16)
        self.compare(block, radius=1, protect_zero=True, amax=block.new_tensor(5.625))

    def test_nonfinite_values_follow_reference(self):
        x = torch.ones(24, 64, device="cuda")
        x[0, 0] = float("nan")
        x[4, 2] = float("inf")
        for opts in ({}, {"stochastic": True}, {"tile": 16}, {"radius": 3},
                     {"global_scale": x.new_tensor(1.)}):
            self.compare(x, **opts)

    def test_ties_zeros_and_repeated_values(self):
        levels = torch.tensor([0., .25, .75, 1.25, 1.75, 2.5, 3.5, 5., 6., 4.,
                               -.25, -.75, -1.25, -2.5, -3.5, -6.], device="cuda")
        for x in (levels.repeat(33, 5), torch.zeros((19, 35), device="cuda")):
            for options in ({"radius": 3}, {"global_scale": x.new_tensor(1.)}):
                self.compare(x, **options)
