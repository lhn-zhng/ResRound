"""A one-step CPU replay of the private rounding sequence restored by the Megatron bridge."""
import unittest

import torch

from h200.megatron_entry import _counter_from_progress
from h200.recipes.core import linear, set_rounding_counter


class MegatronBridgeTests(unittest.TestCase):
    def test_resume_preserves_next_projection_gradients(self):
        torch.manual_seed(3)
        torch.set_num_threads(1)
        x = torch.randn(16, 128, requires_grad=True)
        w = torch.randn(128, 128, requires_grad=True)
        upstream = torch.randn_like(x)
        def run_projection():
            y = linear(x, w, None, "shared_residual", "qkv")
            return torch.autograd.grad(y, (x, w), grad_outputs=upstream)
        try:
            set_rounding_counter(0)
            for _ in range(8):
                run_projection()
            reference = run_projection()
            # Two layers, one microbatch per rank (two samples times four DP ranks).
            position = _counter_from_progress(208, 2, 4, 2, origin=200)
            self.assertEqual(position, 8)
            set_rounding_counter(position)
            replay = run_projection()
            for actual, expected in zip(replay, reference):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        finally:
            set_rounding_counter(0)

    def test_bad_progress_rejected(self):
        for consumed, origin in ((7, 0), (1, 2)):
            with self.assertRaises(ValueError):
                _counter_from_progress(consumed, 2, 4, 2, origin)


if __name__ == "__main__":
    unittest.main()
