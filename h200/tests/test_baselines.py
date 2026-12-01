"""CPU checks for AWR's constraints and calibration/restart of TetraJet-v2."""
import unittest

import torch

from h200.recipes.baselines import _round_weight, after_optimizer_step, make_linear
from h200.recipes.core import quantize
from h200.recipes.tetrajet import _mxfp8, _qdq, _rotate, baseline_recompute


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_all_comparisons_train(self):
        for recipe in ("quartet_ii", "tetrajet_v2", "awr", "sar_awr"):
            with self.subTest(recipe=recipe):
                layer = make_linear(128, 256, True, recipe, "qkv")
                x = torch.randn(2, 32, 128, requires_grad=True)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    y = layer(x)
                y.float().square().mean().backward()
                for v in (x.grad, layer.weight.grad, layer.bias.grad):
                    self.assertTrue(torch.isfinite(v).all())
                    self.assertGreater(v.abs().sum().item(), 0)

    def test_awr_row_guard_and_proposal_budget(self):
        w = torch.randn(64, 256).bfloat16()
        x = torch.randn(96, 256).bfloat16()
        q = quantize(w, tile=16)
        w0 = q.value
        q1 = _round_weight(w, x)
        changed = q1 != w0
        self.assertGreater(changed.sum(), 0)
        self.assertLessEqual(changed.reshape(64, 2, 128).sum(-1).max(), 2)
        # Returned BF16 weights include a final cast. Reconstruct both payloads
        # under the same scale before checking the FP32 guard.
        levels = torch.tensor((0., .5, 1., 1.5, 2., 3., 4., 6.))
        scale = q.scale.expand(-1, -1, 16).reshape_as(w0)
        base = levels[q.codes.abs().long()].copysign(w.float()) * scale
        idx = (q1.float().abs().unsqueeze(-1) / scale.unsqueeze(-1) - levels).abs().argmin(-1)
        refined = levels[idx].copysign(w.float()) * scale
        pre = (x.float() @ (base - w).T).square().sum(0)
        post = (x.float() @ (refined - w).T).square().sum(0)
        self.assertTrue((post <= pre + 1.e-5).all())

    def test_awr_fc2_and_invalidation(self):
        x = torch.randn(8, 128)
        layer = make_linear(128, 128, False, "awr", "qkv")
        layer(x)
        first = layer.cache
        layer(x + 1)
        self.assertIs(first, layer.cache)
        after_optimizer_step(layer, None, 1)
        self.assertIsNone(layer.cache)
        fc2 = make_linear(128, 128, False, "awr", "fc2")
        fc2(x)
        self.assertIsNone(fc2.cache)

    def test_tetra_payload_rotation_and_scale_regions(self):
        x = torch.randn(5, 256)
        x[:, 128:] *= 1.e-4
        q, scales, _ = _qdq(x, detail=True)
        torch.testing.assert_close(_qdq(x[:, :128]), q[:, :128])
        torch.testing.assert_close(_qdq(x[:, 128:]), q[:, 128:])
        torch.testing.assert_close(_rotate(x, 42032).norm(), x.norm())
        torch.testing.assert_close(_qdq(torch.zeros_like(x)), torch.zeros_like(x))
        with torch.random.fork_rng():
            a = _qdq(x, 12012)
            torch.rand(5)
            torch.testing.assert_close(a, _qdq(x, 12012), atol=0, rtol=0)
        self.assertLess(scales[:, 8 * 16:].mean(), scales[:, :128].mean() * 0.001)
        self.assertTrue(torch.isfinite(_mxfp8(x)).all())

    def test_tetra_calibration_and_resume_inside_tracking_window(self):
        layer = make_linear(256, 128, True, "tetrajet_v2", "proj")
        layer.record_start, layer.record_steps = 1, 2
        layer.reset_start, layer.reset_period, layer.reset_window = 4, 4, 1
        x = torch.randn(8, 256)
        x[:, :128] *= 1000
        layer.after_step(1)
        with baseline_recompute():
            layer(x)
        self.assertFalse(layer.calibration_batch.any())
        layer(x)
        layer.after_step(2)
        layer(x)
        layer.after_step(3)
        lo, hi = layer.channel_indices()
        self.assertEqual(hi.numel(), 128)
        self.assertTrue((hi < 128).all())
        y = layer(x.requires_grad_())
        y.float().mean().backward()
        self.assertTrue(torch.isfinite(layer.weight.grad[:, hi]).all())
        self.assertTrue(torch.isfinite(layer.weight.grad[:, lo]).all())
        layer.after_step(4)
        self.assertGreater(layer.indices.numel(), 0)
        saved = {k: v.clone() for k, v in layer.state_dict().items()}
        replay = make_linear(256, 128, True, "tetrajet_v2", "proj")
        replay.reset_start, replay.reset_period, replay.reset_window = 4, 4, 1
        replay.load_state_dict(saved)
        self.assertEqual(replay._ranking_phase, 2)
        self.assertTrue(torch.equal(layer.indices, replay.indices))
        with torch.no_grad():
            layer.weight.mul_(.99)
            replay.weight.mul_(.99)
        for step in (5, 6):
            layer.after_step(step)
            replay.after_step(step)
        self.assertEqual(layer.indices.numel(), 0)
        torch.testing.assert_close(layer.weight, replay.weight, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
