"""Check fused activations against eager PyTorch BF16, including subnormals."""
import unittest
from unittest.mock import patch

import torch

from h200.recipes.activations import RMSNorm, rotary_qk, split_qkv, swiglu


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9,
                     "requires Hopper or newer CUDA GPU")
class ActivationTests(unittest.TestCase):
    def check_paths(self, fn, tensor, gradients):
        expected = None
        for fast in (False, True):
            x = tensor.detach().clone().requires_grad_()
            with patch("h200.recipes.activations.enabled", return_value=fast):
                out = fn(x)
            if not isinstance(out, tuple):
                out = (out,)
            (gradient,) = torch.autograd.grad(out, (x,), gradients)
            if expected is None:
                expected = (*out, gradient)
            else:
                for actual, ref in zip((*out, gradient), expected, strict=True):
                    torch.testing.assert_close(actual, ref, rtol=0., atol=0., equal_nan=True)
                    # Arithmetic agrees at both signs of zero. Compare the
                    # bit pattern separately for the nonzero finite values.
                    checked = torch.isfinite(ref) & (ref != 0)
                    self.assertTrue(torch.equal(actual.view(torch.int16)[checked], ref.view(torch.int16)[checked]))

    def test_swiglu_all_finite_bf16_gates(self):
        rng = torch.Generator(device="cuda").manual_seed(614)
        gates = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        gates = gates[gates.isfinite()].reshape(255, 256)
        values = torch.randn(gates.shape, device="cuda", dtype=torch.bfloat16, generator=rng)
        grad = torch.randn(gates.shape, device="cuda", dtype=torch.bfloat16, generator=rng)
        for scale in (.1, 10.):
            self.check_paths(swiglu, torch.cat((gates, values * scale), dim=1), (grad * scale,))

    def test_rotary_strided_qkv(self):
        rng = torch.Generator(device="cuda").manual_seed(453)
        shape = (2, 61, 8, 3, 128)
        values = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)
        values[0, 0] *= 1.e-39
        phase = torch.randn((61, 1, 128), device="cuda", generator=rng)
        cos, sin = phase.cos().bfloat16(), phase.sin().bfloat16()
        dq = torch.randn_like(values[:, :, :, 0, :])
        dk = dq.transpose(1, 2).contiguous().transpose(1, 2)

        def apply(x):
            q, k, _ = x.unbind(3)
            return rotary_qk(q, k, cos, sin)

        self.check_paths(apply, values, (dq, dk))

        dv = torch.randn_like(dk)
        self.check_paths(lambda x: split_qkv(x, (cos, sin)), values, (dq, dk, dv))

    def test_rms_norm(self):
        rng = torch.Generator(device="cuda").manual_seed(723)
        for width in (128, 2048, 4096):
            shape = (2, 67, width)
            x = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)
            x[0, 1] *= 1.e-39
            x[1, 3] *= 1.e-19
            x.requires_grad_()
            norm = RMSNorm(width, eps=1.e-5, device="cuda", dtype=torch.float32)
            with torch.no_grad():
                norm.weight.normal_(generator=rng)
            grad = torch.randn((67, 2, width), device="cuda", dtype=x.dtype, generator=rng).transpose(0, 1)
            for upstream in (grad, grad.contiguous()):
                with patch("h200.recipes.activations.enabled", return_value=False):
                    reference = norm(x)
                with patch("h200.recipes.activations.enabled", return_value=True):
                    actual = norm(x)
                torch.testing.assert_close(actual, reference, rtol=0., atol=0.)
                expected_grad = torch.autograd.grad(reference, (x, norm.weight), upstream)
                actual_grad = torch.autograd.grad(actual, (x, norm.weight), upstream)
                for result, expected in zip(actual_grad, expected_grad, strict=True):
                    torch.testing.assert_close(result, expected, rtol=0., atol=0.)
