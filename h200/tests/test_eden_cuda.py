"""Bitwise parity of both fused MS-EDEN passes with the CUDA reference."""
import unittest
from unittest.mock import patch

import torch
from h200.recipes.core import _eden, _scale_thresholds


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9,
                     "CUDA compute capability 9.0 or later required")
class EdenCUDATests(unittest.TestCase):
    def test_native_scale_rng(self):
        from h200.recipes.eden_cuda import scale_noise
        for groups, seed in ((1, 0), (8, 1), (71, 67), (688, (1 << 63) - 1)):
            torch.testing.assert_close(scale_noise(seed, groups, "cuda"),
                                       _scale_thresholds(seed, groups, "cuda"), rtol=0, atol=0)

    def test_dequantized_payload(self):
        from h200.recipes.eden_cuda import eden
        gen = torch.Generator(device="cuda").manual_seed(515)
        for rows, width, seed in [(67, 16, 0), (71, 128, 336), (513, 1040, 831),
                                  (1025, 2048, (1 << 63) - 1)]:
            x = torch.randn(rows, width, device="cuda", generator=gen)
            x[0] = 0
            x[1] *= 1e-30
            with patch("h200.recipes.acceleration.enabled", return_value=False):
                expected = _eden(x, seed)
            torch.testing.assert_close(eden(x, seed), expected, rtol=0, atol=0)
