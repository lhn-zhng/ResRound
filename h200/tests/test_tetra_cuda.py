"""Exact CUDA checks for TetraJet payloads, stochastic streams and oscillator state."""
import os
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist

from h200.recipes.baselines import after_optimizer_step
from h200.recipes.tetrajet import TetraLinear, after_tetra_steps, _mxfp8, _qdq, _rotate, baseline_recompute


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9,
                     "requires Hopper or newer")
class TetraCudaTests(unittest.TestCase):
    def exact(self, first, second):
        torch.testing.assert_close(first, second, rtol=0, atol=0, equal_nan=True)

    def test_payloads(self):
        from h200.recipes.tetra_cuda import quantize
        torch.manual_seed(913)
        for matrix in (torch.randn(13, 257, device="cuda"), torch.randn(513, 65, device="cuda").T,
                       torch.randn(513, 257, device="cuda", dtype=torch.bfloat16)):
            matrix[0].zero_()
            matrix[1] *= 1.e-20
            matrix[2, 3] = float("nan")
            matrix[3, 0] = float("inf")
            order = torch.randperm(matrix.size(1), device="cuda")[::2]
            with patch.dict(os.environ, H200_ACCEL="0"):
                for v, selection in ((matrix, None), (matrix[:, order], order)):
                    self.exact(_mxfp8(v), quantize(matrix, order=selection, mx=True))
                    for seed in (None, 0, 4210012333):
                        expected = _qdq(v, seed, detail=True)
                        actual = quantize(matrix, seed, order=selection, detail=True)
                        for want, got in zip(expected, actual):
                            self.exact(want, got)
                        if seed is not None:
                            self.exact(_qdq(_rotate(v, seed), seed),
                                       quantize(matrix, seed, order=selection, rotate=True))

    def _trajectory(self, mode, saved):
        with patch.dict(os.environ, H200_ACCEL=mode):
            torch.manual_seed(42)
            layer = TetraLinear(384, 256).cuda()
            layer.load_state_dict(saved)
            opt = torch.optim.AdamW(layer.parameters(), foreach=False)
            layer.record_start, layer.record_steps = 1, 2
            layer.reset_start, layer.reset_period, layer.reset_window = 4, 4, 1
            steps = []
            for step in range(1, 8):
                opt.zero_grad(set_to_none=True)
                x = torch.randn(2, 32, 384, device="cuda", requires_grad=True)
                with torch.autocast("cuda", torch.bfloat16):
                    with baseline_recompute():
                        layer(x)
                    y = layer(x)
                y.float().square().mean().backward()
                opt.step()
                after_optimizer_step(layer, opt, step)
                steps.append([y.detach().clone(), x.grad.clone(), layer.weight.grad.clone(),
                              layer.bias.grad.clone(), layer.calibration_batch.clone(),
                              *[v.clone() for v in layer.state_dict().values()],
                              *[v.clone() for state in opt.state.values() for v in state.values()],
                              torch.tensor(layer.weight._version), torch.get_rng_state(),
                              torch.cuda.get_rng_state()])
                if step == 4:
                    # Restore the module's variable-length tracking buffers in a new layer.
                    with torch.random.fork_rng():
                        replay = TetraLinear(384, 256).cuda()
                    replay.load_state_dict(layer.state_dict())
                    replay.reset_start, replay.reset_period, replay.reset_window = 4, 4, 1
                    opt_state = opt.state_dict()
                    layer = replay
                    opt = torch.optim.AdamW(layer.parameters(), foreach=False)
                    opt.load_state_dict(opt_state)
            return steps

    def test_training_calibration_and_reset_resume(self):
        saved = TetraLinear(384, 256).state_dict()
        eager, fast = self._trajectory("0", saved), self._trajectory("1", saved)
        for step, (reference, fused) in enumerate(zip(eager, fast), 1):
            for i, (want, got) in enumerate(zip(reference, fused)):
                with self.subTest(step=step, output=i):
                    self.exact(want, got)


@unittest.skipUnless(os.environ.get("WORLD_SIZE") == "2" and torch.cuda.is_available()
                     and torch.cuda.get_device_capability()[0] >= 9,
                     "run via torchrun --standalone --nproc-per-node=2 on Hopper or newer")
class TetraCalibrationNCCLTests(unittest.TestCase):
    def test_grouped_calibration(self):
        rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
        owned = not dist.is_initialized()
        if owned:
            dist.init_process_group("nccl", device_id=device)
            self.addCleanup(dist.destroy_process_group)
        torch.manual_seed(17)
        ref = [TetraLinear(384 + 128 * i, 16).to(device) for i in range(4)]
        fast = [TetraLinear(m.in_features, 16).to(device) for m in ref]
        for left, right in zip(ref, fast):
            right.load_state_dict(left.state_dict())
            for layer in (left, right):
                layer.record_start, layer.record_steps, layer.reset_start = 1, 3, 0
        torch.manual_seed(217 + rank)
        with patch.dict(os.environ, H200_ACCEL="1"):
            for step in range(1, 6):
                for left, right in zip(ref, fast):
                    if left._ranking_phase == 1:
                        for _ in range(2):
                            x = torch.randn(32, left.in_features, device=device) + rank
                            norm = x.float().norm(dim=0)
                            left.calibration_batch.add_(norm)
                            right.calibration_batch.add_(norm)
                    left.after_step(step)
                after_tetra_steps(fast, step)
                for left, right in zip(ref, fast):
                    for key in ("calibration_batch", "calibration_sum", "channel_order", "phase"):
                        self.assertTrue(torch.equal(getattr(left, key), getattr(right, key)), (step, key))
                    across_ranks = right.channel_order.clone()
                    dist.broadcast(across_ranks, src=0)
                    self.assertTrue(torch.equal(right.channel_order, across_ranks))


if __name__ == "__main__":
    unittest.main()
