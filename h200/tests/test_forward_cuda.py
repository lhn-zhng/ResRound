"""Compare the packed projection inputs, split and metadata-free quantizer bit for bit."""
import unittest
from unittest.mock import patch

import torch

from h200.recipes.core import _absolute_max, quantize, shared_weights, split_sar


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9,
                     "requires a Hopper or newer CUDA device")
class ForwardTests(unittest.TestCase):
    def test_split_pack_and_peaks(self):
        from h200.recipes.forward_cuda import pack_activation
        from h200.recipes.pair_fit import fit_pairs
        torch.manual_seed(191)
        data = torch.randn(273, 96, device="cuda", dtype=torch.bfloat16)
        data[::37, ::11] *= 40
        for x in (data, torch.zeros_like(data), torch.full_like(data, -1)):
            with patch("h200.recipes.acceleration.enabled", return_value=False):
                dense, protected = split_sar(x)
                act = quantize(dense, radius=1, protect_zero=True)
                means = (act.value[:, ::2].float() + act.value[:, 1::2].float()) * .5
                xwide = torch.cat((act.value, quantize(means, global_scale=act.global_scale).value), 1)
                weights = quantize(x, radius=3)
                main, tail, effective = shared_weights(x, weights)
            for actual, expected in zip(split_sar(x), (dense, protected)):
                self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))
            for src in (x, x.T):
                self.assertEqual(_absolute_max(src).item(), src.abs().amax().item())
            actual = pack_activation(act.value, act.global_scale)
            wide, weff = fit_pairs(x, weights, packed=True, peak=_absolute_max(x))
            for got, expected in ((actual, xwide), (wide, torch.cat((main, tail), 1)), (weff, effective)):
                self.assertTrue(torch.equal(got.view(torch.int16), expected.view(torch.int16)))
        data[-1, -1] = float("nan")
        self.assertTrue(_absolute_max(data.T).isnan().item())

    def test_optional_metadata_preserves_values_and_rng(self):
        x = torch.randn(517, 2048, device="cuda", dtype=torch.bfloat16)
        for matrix, options in ((x, {"stochastic": True}), (x, {"radius": 3}),
                                (x.T, {"tile": 16}), (x[:, :63], {"four_six": True})):
            rng = torch.cuda.get_rng_state()
            expected = quantize(matrix, **options)
            end = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(rng)
            actual = quantize(matrix, metadata=False, **options)
            self.assertTrue(torch.equal(actual.value, expected.value))
            self.assertTrue(torch.equal(actual.global_scale, expected.global_scale))
            self.assertTrue(torch.equal(torch.cuda.get_rng_state(), end))
            self.assertIsNone(actual.codes)
            self.assertIsNone(actual.scale)
