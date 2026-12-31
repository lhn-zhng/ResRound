import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from h200.qwen import inputs
from h200.qwen_audit import digest_batch, fingerprint, global_digest, initialize
from h200.qwen_compare import stats
from h200.qwen_model import Config, Qwen, Projection
from h200.recipes import core
from h200.qwen_tp2 import merge


class Windows:
    def rows(self, start, count):
        return torch.arange(start*17, (start+count)*17).view(count, 17)


class Reference(unittest.TestCase):
    def test_distributed_hash(self):
        # Real input ordering, also on CPU-only test hosts.
        results = []
        with patch.object(torch.Tensor, "pin_memory", lambda x: x):
            for world in (1, 8, 16, 32):
                parts = []
                for rank in range(world):
                    rows = inputs(Windows(), None, 37, rank, world, 3, 192)
                    keys = list(core.global_keys(37, rank, world, 64//world, 4))
                    parts.append(digest_batch(rows, 3, keys))
                results.append(global_digest(parts))
        self.assertEqual(len(set(results)), 1)
        self.assertNotEqual(results[-1], global_digest(list(reversed(parts))))
        left = Windows().rows(0, 192)
        right = left.clone()
        right[-1, -1] += 1
        self.assertNotEqual(digest_batch(left, 3), digest_batch(right, 3))

    def test_initialization(self):
        cfg = Config(2, 128, 256, 4, 2, 32, 512, 32)
        nets = [Qwen(arm, config=cfg).bfloat16() for arm in ("bf16", "quartet_ii")]
        ref = dict(nets[0].named_parameters())
        tp = [{}, {}]
        for key, v in ref.items():
            if key == 'final':
                name, axis = 'decoder.final_layernorm.weight', None
            elif key == 'embedding.weight':
                name, axis = 'embedding.word_embeddings.weight', 0
            else:
                _, i, suffix = key.split('.', 2)
                field, axis = {
                    'in_norm': ('self_attention.linear_qkv.layer_norm_weight', None),
                    'q_norm': ('self_attention.q_layernorm.weight', None),
                    'k_norm': ('self_attention.k_layernorm.weight', None),
                    'qkv.weight': ('self_attention.linear_qkv.weight', 0),
                    'proj.weight': ('self_attention.linear_proj.weight', 1),
                    'post_norm': ('mlp.linear_fc1.layer_norm_weight', None),
                    'fc1.weight': ('mlp.linear_fc1.weight', 'pair'),
                    'fc2.weight': ('mlp.linear_fc2.weight', 1),
                }[suffix]
                name = f'decoder.layers.{i}.{field}'
            if axis == 'pair':
                g0, g1, u0, u1 = v.chunk(4)
                chunks = (torch.cat((g0, u0)), torch.cat((g1, u1)))
            else:
                chunks = (v, v) if axis is None else v.chunk(2, dim=axis)
            for shard, piece in zip(tp, chunks):
                shard['module.module.' + name] = piece.detach().clone()
        merged = merge(tp, cfg.layers)
        for key in ref:
            self.assertTrue(torch.equal(merged[key], ref[key]))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'init.pt'
            torch.save(merged, path)
            initialize(nets[1], path)
        tp[1]['module.module.decoder.final_layernorm.weight'].zero_()
        with self.assertRaises(ValueError):
            merge(tp, cfg.layers)
        self.assertEqual(fingerprint(nets[0]), fingerprint(nets[1]))
        with torch.no_grad():
            nets[0].final[0] *= 2
        self.assertNotEqual(fingerprint(nets[0]), fingerprint(nets[1]))

    def test_both_operands_use_46(self):
        torch.manual_seed(1234)
        proj = Projection(128, 128, "quartet_ii").bfloat16()
        x = torch.randn(128, 128).bfloat16()
        with torch.no_grad():
            qx = core.quantize(x, four_six=True).value
            qw = core.quantize(proj.weight, four_six=True).value
            expected = qx @ qw.T
            torch.testing.assert_close(proj(x), expected, rtol=0, atol=0)
            self.assertFalse(torch.equal(expected, core.quantize(x).value @ qw.T))
            self.assertFalse(torch.equal(expected, qx @ core.quantize(proj.weight).value.T))
            torch.testing.assert_close(proj.eval()(x), x @ proj.weight.T, rtol=0, atol=0)

    def test_comparison(self):
        self.assertEqual(stats([0,0], [1,0])["exact_fraction"], .5)
        self.assertEqual(stats([1,1], [2,2])["relative_l2"], 1.)


if __name__ == "__main__":
    unittest.main()
