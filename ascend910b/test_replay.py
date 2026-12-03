"""Exercise training/recompute/caching interactions on a workstation without torch_npu."""
import copy
from contextlib import ExitStack
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from . import RECIPES
from h200.model import CONFIGS, LanguageModel
from h200.recipes import core, tetrajet
from h200.recipes.core import set_rounding_counter
from h200.recipes.weight_cache import active_weight_cache, weight_cache


class ReplayTests(unittest.TestCase):
    def test_tile_weight_reuse(self):
        torch.set_num_threads(1)
        for recipe in ("sar", "nvfp4"):
            for budget, expected in ((8, 1), (0, 2)):
                with self.subTest(recipe=recipe, budget=budget), ExitStack() as ctx:
                    ctx.enter_context(patch("h200.recipes.core.ascend.accelerated", return_value=True))
                    ctx.enter_context(patch("h200.recipes.weight_cache.accelerated", return_value=True))
                    count = ctx.enter_context(patch.object(core, "quantize", wraps=core.quantize))
                    ctx.enter_context(weight_cache(budget))
                    x = torch.randn(32, 128, requires_grad=True)
                    w = torch.randn(128, 128, requires_grad=True)
                    core.linear(x, w, None, recipe, "fc1").sum().backward()
                    self.assertEqual(sum(c.kwargs.get("tile") == 16 for c in count.call_args_list), expected)

    def test_large_weight_cache_invalidates_after_update(self):
        torch.set_num_threads(1)
        torch.manual_seed(12)
        weight = torch.randn(2048, 2048)
        for recipe in ("strong_no_residual", "nvfp4"):
            tile, radius = (1, 3) if recipe == "strong_no_residual" else (16, 0)
            def projection():
                return core._projection_weights(weight, recipe, tile, radius, False, False, False)[0]
            with self.subTest(recipe=recipe), patch.object(core.ascend, "accelerated", return_value=True), \
                    patch("h200.recipes.weight_cache.accelerated", return_value=True), weight_cache(1):
                cache = active_weight_cache()
                expected = projection()
                self.assertEqual(cache.used, 4 + weight.numel() // (16 * tile))
                with patch.object(core.ascend, "row_search", side_effect=AssertionError("repeated search")):
                    torch.testing.assert_close(projection(), expected, rtol=0, atol=0)
                weight.mul_(.5)
                torch.testing.assert_close(projection(), core.quantize(weight.bfloat16(), tile=tile, radius=radius).value,
                                           rtol=0, atol=0)
                self.assertEqual(cache.used, 4 + weight.numel() // (16 * tile))

    def test_pair_cache_hit_and_version(self):
        torch.set_num_threads(1)
        weight = torch.randn(2048, 2048)
        def projection():
            return core._projection_weights(weight, "shared_residual", 1, 3, False, True, True)[2]
        for host in (False, True):
            with self.subTest(host=host), patch.object(core.ascend, "accelerated", return_value=True), \
                    patch("h200.recipes.weight_cache.accelerated", return_value=True), \
                    weight_cache(2, pair_bytes=0 if host else 2**20, host_pair_mib=int(host)):
                first = projection()
                with patch.object(core.ascend, "_fit_pairs", side_effect=AssertionError("repeated pair search")):
                    torch.testing.assert_close(projection(), first, rtol=0, atol=0)
                cache = active_weight_cache()
                self.assertEqual((cache.host_pairs if host else cache.pairs).used, 2**20)
                self.assertEqual(cache.used, 2**18 + 4)
                weight.mul_(.75)
                ref = core.ascend.shared_projection(weight.bfloat16(), weight.bfloat16().abs().amax().float(), True)[1]
                torch.testing.assert_close(projection(), ref, rtol=0, atol=0)

    def test_frozen_tetra_gradients(self):
        torch.manual_seed(916)
        layer = tetrajet.TetraLinear(256, 128)
        layer.channel_order.copy_(torch.randperm(256))
        layer._ranking_phase = 2
        x = torch.randn(48, 256, dtype=torch.bfloat16, requires_grad=True)
        grad = torch.randn(48, 128, dtype=torch.bfloat16)
        def gradients():
            torch.manual_seed(41)
            return torch.autograd.grad(layer(x), (x, layer.weight, layer.bias), grad)
        baseline = gradients()
        with patch("h200.recipes.tetrajet.ascend.accelerated", return_value=True):
            for fast, expected in zip(gradients(), baseline):
                torch.testing.assert_close(fast, expected, rtol=0, atol=0)

    def test_all_recipes_preserve_updates(self):
        torch.set_num_threads(1)
        tokens = torch.arange(128).view(1, -1)
        def cpu_attention(q, k, v, dropout):
            return F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                dropout_p=dropout, is_causal=True).transpose(1, 2)
        for recipe in RECIPES:
            with self.subTest(recipe=recipe):
                torch.manual_seed(147)
                base = LanguageModel(CONFIGS["smoke"], recipe)
                fast = copy.deepcopy(base)
                def grads(model):
                    torch.manual_seed(1234)
                    set_rounding_counter(0)
                    for _ in range(2):
                        with torch.autocast("cpu", dtype=torch.bfloat16):
                            loss = model(tokens).float().square().mean()
                        loss.backward()
                    return [p.grad for p in model.parameters()]
                if recipe == "tetrajet_v2":
                    for model in (base, fast):
                        for layer in model.modules():
                            if isinstance(layer, tetrajet.TetraLinear):
                                layer._ranking_phase = 2
                                layer.channel_order.copy_(layer.channel_order.flip(0))
                expected = grads(base)
                # Exercise both whole blocks and mixed block/projection boundaries.
                fast.projection_checkpoint_layers = 1
                fast.host_fc1_cache_mib = 1
                fast.host_qkv_cache_mib = 1
                fast.split_checkpoint_layers = 1
                with ExitStack() as ctx:
                    for symbol in ("h200.model.ascend.accelerated", "h200.recipes.weight_cache.accelerated",
                                   "h200.recipes.replay_linear.accelerated"):
                        ctx.enter_context(patch(symbol, return_value=True))
                    ctx.enter_context(patch("h200.model.ascend.attention", cpu_attention))
                    for mib in (8, 0):
                        fast.zero_grad(set_to_none=True)
                        with weight_cache(mib):
                            actual = grads(fast)
                        for a, b in zip(actual, expected):
                            torch.testing.assert_close(a, b, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
