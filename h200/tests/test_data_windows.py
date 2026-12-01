import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from h200.stream import Windows

class WindowTests(unittest.TestCase):
    def test_distributed_windows_and_wrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.bin"
            np.arange(65, dtype="<u4").tofile(path)
            windows = Windows(path, length=8, vocab=100, seed=42)
            a, b = windows.batch(0, 8, "cpu")
            self.assertEqual(set(a[:, 0].tolist()), set(range(0, 64, 8)))
            self.assertTrue(torch.equal(a[:, 1:], b[:, :-1]))
            self.assertTrue(torch.equal(a[4:6], windows.batch(4, 2, "cpu")[0]))
            self.assertEqual(set(windows.batch(8, 8, "cpu")[0][:, 0].tolist()), set(range(0, 64, 8)))
