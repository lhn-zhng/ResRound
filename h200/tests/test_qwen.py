"""Offline and optional on-device tests for the standalone 4B path."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F

from h200.qwen import BATCH, STEPS, lr_at, prune
from h200.qwen_results import summarize
from h200.qwen_model import Qwen, Config, norm
from h200.qwen_dp import ShardedAdam
from h200.recipes import core


class Train(unittest.TestCase):
    def test_schedule(self):
        with torch.device("meta"):
            model = Qwen("bf16")
        self.assertEqual(sum(p.numel() for p in model.parameters()), 4022468096)
        self.assertEqual(BATCH*STEPS*model.config.length, 40000290816)
        self.assertEqual(lr_at(0), 0.)
        self.assertAlmostEqual(lr_at(1000), 3.e-4)
        self.assertAlmostEqual(lr_at(STEPS), 1.5e-5)

    def test_checkpoint_retention(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for step in (10000, 10500, 11000, 11500, 12000):
                path = root / f"step-{step:06d}"
                path.mkdir()
                sig = {"world": 1, "recipe": "bf16" if step != 10500 else "unrelated"}
                (path/"state.json").write_text(json.dumps({"signature": sig, "step": step}))
                (path/"rank-0.pt").touch()
            prune(root, sig, 2)
            self.assertEqual(sorted(x.name for x in root.iterdir()),
                             ["step-010000", "step-010500", "step-011500", "step-012000"])

    def test_summary(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            config = dict(event="start", step=0, benchmark=1, warmup=1, architecture={}, world=8,
                          seed=42, parameters=1, data="synthetic", batch=192, torch="test",
                          device="test", accel="1", separate_eden=False, standard_qdq=False,
                          micro=3, attention="sdpa", recompute=0, cache=True, overlap=True)
            for i, arm in enumerate(["bf16", "quartet_ii", "quartet_ii"]):
                target = root / str(i)
                target.mkdir()
                events = [dict(config, recipe=arm),
                          dict(event="benchmark", measured=1, window_tokens_s=3-i,
                               median_tokens_s=i+1, peak_bytes=0)]
                (target/"metrics.jsonl").write_text("\n".join(map(json.dumps, events)))
            self.assertEqual(summarize(root), {"bf16": 3, "quartet_ii": 2})
            events[0]["world"] = 64
            (target/"metrics.jsonl").write_text("\n".join(map(json.dumps, events)))
            with self.assertRaises(ValueError):
                summarize(root)

    def test_rotations_and_recompute(self):
        cfg = Config(2, 128, 256, 4, 2, 32, 512, 32)
        tokens = torch.randint(512, (2, 33))
        for recipe in ("bf16", "quartet_ii"):
            def evaluate(recompute):
                torch.manual_seed(123)
                net = Qwen(recipe, recompute=recompute, config=cfg).bfloat16()
                core.set_rounding_counter(36)
                loss = net(tokens[:, :-1], tokens[:, 1:])
                if recompute and recipe == "quartet_ii":
                    with core.rotations(core.sign_batch(36, 8, int(os.getenv("RANK", 0)))):
                        loss.backward()
                else:
                    loss.backward()
                self.assertEqual(core._rounding_counter, 36 if recipe == "bf16" else 44)
                return loss.detach(), [p.grad.clone() for p in net.parameters()]
            torch.testing.assert_close(evaluate(0), evaluate(2), atol=0, rtol=0)
        core.set_rounding_counter(0)

    def test_optimizer(self):
        torch.manual_seed(16)
        net, ref = [torch.nn.Linear(12, 8) for _ in range(2)]
        ref.load_state_dict(net.state_dict())
        opt = ShardedAdam(net, 1, 0, limit=32)
        standard = torch.optim.AdamW([dict(params=[ref.weight], weight_decay=.1),
                                      dict(params=[ref.bias], weight_decay=0.)],
                                     lr=.001, betas=(.9, .95))
        for _ in range(3):
            opt.begin()
            standard.zero_grad()
            for i in range(2):
                x = torch.randn(3, 12)
                opt.backward(net(x).square().sum(), i, 2)
                (ref(x).square().sum()/2).backward()
            expected = torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.)
            actual = opt.step(.001)
            standard.step()
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(net.state_dict(), ref.state_dict())


@unittest.skipUnless(torch.cuda.is_available(), "Requires a free GPU")
class Cuda(unittest.TestCase):
    @torch.no_grad()
    def test_row16(self):
        for x in [torch.zeros(16, 128, device="cuda", dtype=torch.bfloat16),
                  torch.randn(128, 2560, device="cuda", dtype=torch.bfloat16)]:
            with patch.dict(os.environ, H200_QWEN_QDQ="0", H200_ACCEL="1"):
                a = core.quantize(x, metadata=False)
            with patch.dict(os.environ, H200_QWEN_QDQ="1", H200_ACCEL="1"):
                b = core.quantize(x, metadata=False)
            torch.testing.assert_close((a.value, a.global_scale), (b.value, b.global_scale), atol=0, rtol=0)

    def test_pair(self):
        from h200.recipes.paired_eden import pair
        basis = core._signed_rotation(core.sign_batch(0, 1, 0)[0].cuda())
        for ta, tb in ((True, True), (False, True), (False, False)):
            def sample(m, transpose):
                x = torch.randn((m, 256), device="cuda", dtype=torch.bfloat16)
                return x.T.contiguous().T if transpose else x
            a, b = sample(64, ta), sample(96, tb) * .01
            sa, sb = core._key(10, "a"), core._key(23, "b")
            actual = pair(a, b, basis, sa, sb)
            expected = core._rotated_eden(a, basis, sa), core._rotated_eden(b, basis, sb)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_norm_and_head(self):
        from h200.qwen_cuda import HeadLoss
        def rand(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        x, w = rand(32, 6, 128)[:, :4], rand(128)
        angle = torch.randn(8, 64, device="cuda")
        args = x, w, angle.cos(), angle.sin(), 2
        with patch.dict(os.environ, H200_ACCEL="0"):
            a = norm(*args)
        with patch.dict(os.environ, H200_ACCEL="1"):
            b = norm(*args)
        torch.testing.assert_close(a, b, atol=.025, rtol=.02)
        dy = torch.randn_like(a)
        torch.testing.assert_close(torch.autograd.grad(a, (x, w), dy),
                                   torch.autograd.grad(b, (x, w), dy), atol=.05, rtol=.02)
        x, w = rand(2, 16, 128), rand(4352, 128)
        labels = torch.randint(4352, (32,), device="cuda")
        a = F.cross_entropy(F.linear(x.flatten(0, 1), w).float(), labels)
        b = HeadLoss.apply(x, w, labels)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(torch.autograd.grad(a, (x, w)),
                                   torch.autograd.grad(b, (x, w)), atol=.001, rtol=.02)


if __name__ == "__main__":
    unittest.main()
