"""Compare the signed basis against sign-multiplying the original operands."""
import unittest

import torch

from h200.recipes.core import _apply_rotation, _eden, _rotate, _rotated_eden, _signed_rotation


class RotationTests(unittest.TestCase):
    def check_rotation(self, device):
        rng = torch.Generator(device=device).manual_seed(123)
        for size in (16, 128):
            signs = torch.randint(2, (size,), device=device, generator=rng) * 2 - 1
            matrix = _signed_rotation(signs)
            for shape in ((65, 256), (128, 67), (16, 13)):
                data = torch.randn(shape, device=device, generator=rng).bfloat16()
                for x in (data, data.T, data[:, 1::2]):
                    expected = _rotate(x, signs)
                    for dtype in (torch.float32, torch.bfloat16):
                        with self.subTest(size=size, shape=x.shape, stride=x.stride(), dtype=dtype):
                            torch.testing.assert_close(_apply_rotation(x, matrix, dtype),
                                                       expected.to(dtype), rtol=0, atol=0)

    def test_cpu(self):
        self.check_rotation("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda(self):
        self.check_rotation("cuda")

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9,
                         "requires Hopper or newer")
    def test_fused_eden(self):
        rng = torch.Generator(device="cuda").manual_seed(316)
        signs = torch.randint(2, (128,), device="cuda", generator=rng) * 2 - 1
        matrix = _signed_rotation(signs)
        for rows, cols, seed in ((35, 213, 0), (513, 512, (1 << 63) - 1), (8192, 1024, 4529)):
            values = torch.randn((rows, cols), device="cuda", generator=rng).bfloat16()
            values[0] = 0
            values[1] *= 1e-20
            for x in (values, values.T):
                with self.subTest(shape=x.shape, stride=x.stride()):
                    expected = _eden(_rotate(x, signs), seed)
                    torch.testing.assert_close(_rotated_eden(x, matrix, seed),
                                               expected, rtol=0, atol=0)
