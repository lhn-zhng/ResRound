"""Compare optimizer updates, validation and successive rounding streams on CUDA."""
import os
import unittest
from unittest.mock import patch

import torch
from h200.model import CONFIGS, LanguageModel
from h200.recipes.core import set_rounding_counter
from h200.recipes.weight_cache import weight_cache
from h200.train import token_loss


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9,
                     "requires a Hopper or newer CUDA GPU")
class AcceleratedTrainingTests(unittest.TestCase):
    def _trajectory(self, mode, recipe, cache_mib=0, replay_output_cache_mib=0, replay_qkv_cache_mib=0):
        cfg = CONFIGS["smoke"]
        with patch.dict(os.environ, H200_ACCEL=mode):
            torch.manual_seed(1234)
            set_rounding_counter(0)
            with torch.device("cuda"):
                net = LanguageModel(cfg, recipe, recompute=True, replay_output_cache_mib=replay_output_cache_mib,
                                        replay_qkv_cache_mib=replay_qkv_cache_mib)
                tokens = torch.randint(cfg.vocab, (1, cfg.context + 1))
            optimizer = torch.optim.AdamW(net.parameters(), foreach=False)
            losses = []
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                with weight_cache(cache_mib):
                    with torch.autocast("cuda", torch.bfloat16):
                        loss = token_loss(net(tokens[:, :-1]), tokens[:, 1:])
                    loss.backward()
                optimizer.step()
                losses.append(loss.detach().cpu())
            net.eval()
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                losses.append(token_loss(net(tokens[:, :-1]), tokens[:, 1:]).cpu())
            return (torch.stack(losses), torch.cuda.get_rng_state(), torch.get_rng_state(),
                    {name: value.cpu() for name, value in net.state_dict().items()})

    def test_weight_cache_matches_recomputation(self):
        try:
            for recipe in ("shared_residual", "nvfp4", "tetrajet_v2"):
                with self.subTest(recipe=recipe):
                    ref = self._trajectory("1", recipe)
                    cached = self._trajectory("1", recipe, cache_mib=8)
                    for left, right in zip(ref[:3], cached[:3], strict=True):
                        torch.testing.assert_close(left, right, rtol=0, atol=0)
                    for name, tensor in ref[3].items():
                        torch.testing.assert_close(tensor, cached[3][name], rtol=0, atol=0)
        finally:
            set_rounding_counter(0)

    def test_terminal_projection_replay(self):
        from h200.recipes.weight_cache import checkpoint_context

        def replay_full_projection(context, **_options):
            return checkpoint_context(context, omit_terminal_output=False)

        try:
            recipes = ("shared_residual", "nvfp4", "quartet_ii", "tetrajet_v2",
                       "sar_qii_joint_corrected")
            for recipe in recipes:
                with self.subTest(recipe=recipe):
                    with patch("h200.model.checkpoint_context", replay_full_projection):
                        original = self._trajectory("1", recipe, cache_mib=1)
                    optimized = self._trajectory("1", recipe, cache_mib=1)
                    for left, right in zip(original[:3], optimized[:3], strict=True):
                        torch.testing.assert_close(left, right, rtol=0, atol=0)
                    for name, tensor in original[3].items():
                        torch.testing.assert_close(tensor, optimized[3][name], rtol=0, atol=0)
        finally:
            set_rounding_counter(0)

    def test_projection_output_replay(self):
        try:
            recipes = ("bf16", "shared_residual", "nvfp4", "quartet_ii", "tetrajet_v2",
                       "sar_qii_joint_corrected")
            for recipe in recipes:
                with self.subTest(recipe=recipe):
                    expected = self._trajectory("1", recipe, cache_mib=1)
                    cached = self._trajectory("1", recipe, cache_mib=1, replay_output_cache_mib=1,
                                              replay_qkv_cache_mib=1)
                    for a, b in zip(expected[:3], cached[:3], strict=True):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
                    for name, tensor in expected[3].items():
                        torch.testing.assert_close(tensor, cached[3][name], rtol=0, atol=0)
        finally:
            set_rounding_counter(0)

    def test_matched_trajectories(self):
        try:
            for recipe in ("shared_residual", "strong_no_residual", "nvfp4"):
                with self.subTest(recipe=recipe):
                    eager = self._trajectory("0", recipe)
                    fused = self._trajectory("1", recipe)
                    for left, right in zip(eager[:3], fused[:3]):
                        torch.testing.assert_close(left, right, rtol=0, atol=0)
                    for name, tensor in eager[3].items():
                        torch.testing.assert_close(tensor, fused[3][name], rtol=0, atol=0,
                                                   msg=lambda error: f"{recipe} {name}: {error}")
        finally:
            set_rounding_counter(0)
