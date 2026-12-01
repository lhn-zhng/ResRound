"""Reference equivalence for cached weights and the BF16-FC2 counterfactual."""
import unittest

import torch

from h200.diagnostics.mechanisms import QuantizedLinear, block_forward


class FrozenTests(unittest.TestCase):
    @torch.no_grad()
    def test_fixed_weight_cache_and_metadata(self):
        rng = torch.Generator().manual_seed(17)
        x = torch.randn(131, 128, generator=rng).bfloat16()
        x[::4, ::7] *= 25
        weight = torch.randn(97, 128, generator=rng).bfloat16()
        reference = QuantizedLinear(weight)
        cached = QuantizedLinear(weight, fixed_weights=True)
        for layer in (reference, cached):
            layer.calibrate(x.flip([0]))
        self.assertTrue(torch.equal(reference.cached_ranking, cached.cached_ranking))
        for method in ("bf16", "te", "sar", "occ", "occ_same_mask_removal", "hcp_full_cached",
                       "hcp_alg1_dynamic", "hcp_o2_plus_dynamic", "hcp_o2_minus_dynamic"):
            with self.subTest(method=method):
                expected, meta = reference.run(x, method, cost_factor=8)
                actual, cached_meta = cached.run(x, method, cost_factor=8)
                values, skipped = cached.run(x, method, cost_factor=8, metadata=False)
                self.assertEqual(meta, cached_meta)
                self.assertEqual({}, skipped)
                self.assertTrue(torch.equal(expected, actual))
                self.assertTrue(torch.equal(expected, values))

    @torch.no_grad()
    def test_second_fc2_uses_the_same_hidden_state(self):
        rng = torch.Generator().manual_seed(203)
        def rand(*shape):
            return (torch.randn(*shape, generator=rng) * .05).bfloat16()
        x = rand(1, 13, 128)
        weights = {name: rand(*shape) for name, shape in
                   dict(qkv=(384,128), proj=(128,128), fc1=(512,128), fc2=(128,256)).items()}
        weights.update(norm1=torch.ones(128).bfloat16(), norm2=torch.ones(128).bfloat16())
        layers = {name: QuantizedLinear(weights[name]) for name in ("qkv", "proj", "fc1", "fc2")}
        def te(name, value):
            return layers[name].run(value, "te")[0]
        def fc2_control(name, value):
            return layers[name].run(value, "bf16" if name == "fc2" else "te")[0]
        expected, _ = block_forward(x, weights, fc2_control)
        _, extra = block_forward(x, weights, te, bf16_fc2=True)
        self.assertTrue(torch.equal(expected, extra["bf16_fc2_output"]))
