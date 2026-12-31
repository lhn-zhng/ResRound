import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from h200.model import LanguageModel, ModelConfig
from h200.qwen_model import Config, Qwen
from h200.recipes import core, qii_variants as variants


class Variants(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.cfg = Config(5,128,256,4,2,32,512,32)

    def test_hcp(self):
        x = torch.randn(32,128).bfloat16()
        w = torch.randn(64,128).bfloat16()
        a, b = variants.patch(x,w)
        xq = variants._q(x)
        wq = variants._q(w, tile=16)
        rx, rw = x-xq, w-wq
        idx = (rx.float().abs().mean(0) + rw.float().abs().mean(0)).topk(12).indices
        self.assertEqual(a.size(1),152)
        self.assertTrue(torch.equal(a[:,128:140], xq[:,idx]))
        self.assertTrue(torch.equal(b[:,128:140], rw[:,idx]))
        self.assertTrue(torch.equal(a[:,140:], rx[:,idx]))
        self.assertTrue(torch.equal(b[:,140:], wq[:,idx]))

    def test_chon_gqa_and_last_four(self):
        net = Qwen('quartet_ii', config=self.cfg).bfloat16()
        variants.install(net, 'chon')
        x = torch.randn(1,32,128,dtype=torch.bfloat16,requires_grad=True)
        p = net.layers[0].qkv
        ref = F.linear(x,p.weight)
        y = p(x)
        self.assertTrue(torch.equal(y.view(32,2,4,32)[:,:,3],ref.view(32,2,4,32)[:,:,3]))
        self.assertFalse(torch.equal(y,ref))
        # A V-only upstream gradient must never visit the low-bit path.
        g = torch.zeros_like(y)
        g.view(32, 2, 4, 32)[:, :, 3].normal_()
        dx, dw = torch.autograd.grad(y, (x, p.weight), g)
        v = p.weight.view(2, 4, 32, 128)[:, 3].reshape(-1, 128)
        gv = g.view(32, 2, 4, 32)[:, :, 3].reshape(32, -1)
        self.assertTrue(torch.equal(dx.flatten(0, 1), gv @ v))
        self.assertFalse(dw.view(2, 4, 32, 128)[:, :3].count_nonzero())
        self.assertTrue(torch.equal(dw.view(2, 4, 32, 128)[:, 3].reshape(-1, 128),
                                    gv.T @ x.flatten(0, 1)))
        for layer in net.layers[1:]:
            for field in ('qkv','proj','fc1','fc2'):
                self.assertEqual(getattr(layer,field).recipe,'bf16')
        self.assertTrue(torch.equal(p.eval()(x),ref))

    def test_chon_backward_operands(self):
        # FPROP-only HCP. Inspect DGRAD and WGRAD independently of te_backward.
        x = torch.randn(32, 128, dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)
        g = torch.randn(32, 64, dtype=torch.bfloat16)
        y = variants.chon(x, w, None)
        torch.manual_seed(71)
        with patch.object(core, 'quantize', wraps=core.quantize) as call:
            y.backward(g)
        signatures = [(tuple(a[0].shape), kw.get('tile', 1), kw.get('stochastic', False))
                      for a, kw in call.call_args_list]
        self.assertEqual(signatures, [((32, 64), 1, True), ((128, 64), 16, False),
                                     ((64, 32), 1, True), ((128, 32), 1, False)])
        signs = core._te_signs(x.device)
        torch.manual_seed(71)
        dx = variants._q(g, sr=True) @ variants._q(w.T, tile=16).T
        gt = variants._q(core._rotate(g.T, signs).bfloat16(), sr=True)
        xt = variants._q(core._rotate(x.T, signs).bfloat16())
        self.assertTrue(torch.equal(x.grad, dx))
        self.assertTrue(torch.equal(w.grad, gt @ xt.T))

    def test_metis_quantization_order(self):
        # The 0.25 midpoint selects 0 with a scale of 1. Decoding may round
        # that scale down, but it must not change the selected FP4 code.
        a = torch.zeros(3, 16)
        a[0, :2] = torch.tensor([6., .25])
        a[1, 0] = 6.4
        decoded = variants._metis_qdq(a)
        self.assertLess(decoded[0, 0], 6.)
        self.assertEqual(decoded[0, 1], 0.)
        self.assertTrue(torch.equal(decoded[2], a[2]))
        torch.manual_seed(42)
        stochastic = variants._metis_qdq(a, sr=True)
        self.assertTrue(torch.isfinite(stochastic).all())

    def test_metis_gradients(self):
        p = torch.nn.Linear(128, 64, bias=False)
        with torch.no_grad():
            variants._factorize(p, True)
        self.assertEqual(p.s.shape, (16,))
        x = torch.randn(2, 32, 128, requires_grad=True)
        g = torch.randn(2, 32, 64)
        torch.manual_seed(27)
        with patch.object(variants, '_metis_qdq', wraps=variants._metis_qdq) as q:
            y = variants.metis(x, p)
            grads = torch.autograd.grad(y, (x, p.weight, p.u, p.s, p.vt), g)
        calls = [(tuple(a[0].shape), kw.get('sr', False)) for a, kw in q.call_args_list]
        self.assertEqual(calls, [((16, 64), False), ((16, 128), False), ((64, 128), False),
                                 ((64, 128), False), ((16, 64), True), ((16, 64), True),
                                 ((64, 64), True)])
        torch.manual_seed(27)
        a = variants._dynamic(x.detach().flatten(0, 1), sr=False)
        r = variants._metis_qdq(p.weight.detach())
        d = variants._dynamic(g.flatten(0, 1), sr=True)
        low = F.linear(F.linear(x, p.vt) * p.s, p.u)
        dx, du, ds, dv = torch.autograd.grad(low, (x, p.u, p.s, p.vt), g)
        self.assertTrue(torch.equal(y, low + (a @ r.T).view_as(y)))
        expected = (dx + (d @ r).view_as(dx), d.T @ a, du, ds, dv)
        for actual, ref in zip(grads, expected):
            self.assertTrue(torch.equal(actual, ref))

    def test_metis_packed_layout(self):
        net = Qwen('quartet_ii', config=self.cfg).eval()
        x = torch.randn(1, 32, 128)
        layer = net.layers[0]
        refs = [p(x) for p in (layer.qkv, layer.fc1)]
        variants.install(net, 'metis')
        self.assertEqual([len(p.parts) for p in (layer.qkv, layer.fc1)], [3, 2])
        for p, ref in zip((layer.qkv, layer.fc1), refs):
            torch.testing.assert_close(p(x), ref, atol=2e-6, rtol=1e-5)
        with torch.device("meta"):
            full = Qwen('quartet_ii')
            variants.install(full, 'metis', split=False)
        self.assertEqual(sum(p.numel() for p in full.parameters()), 4055502272)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA/Triton regression')
    def test_metis_transposed_factors(self):
        for dtype in (torch.bfloat16, torch.float32):
            for length in (1024, 2560, 4096, 9728, 12288):
                x = torch.randn(length, 16, device='cuda', dtype=dtype).T
                x[0].zero_()
                for sr in (False, True):
                    def run(flag):
                        torch.cuda.manual_seed(97)
                        with patch.dict(os.environ, H200_VARIANT_FAST=flag):
                            y = variants._metis_qdq(x, sr=sr)
                        return y, torch.cuda.get_rng_state()
                    ref, state = run('0')
                    fast, new_state = run('1')
                    self.assertTrue(torch.equal(ref, fast))
                    self.assertTrue(torch.equal(state, new_state))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA/Triton regression')
    def test_variant_fast_paths(self):
        for method in ('metis', 'chon'):
            net = Qwen('quartet_ii', config=self.cfg, recompute=5).cuda().bfloat16()
            variants.install(net, method)
            tokens = torch.arange(32, device='cuda').view(1, -1)
            def run(flag):
                net.zero_grad(set_to_none=True)
                torch.manual_seed(101)
                with patch.dict(os.environ, H200_VARIANT_FAST=flag, H200_QWEN_QDQ='1'):
                    loss = net(tokens, tokens)
                    loss.backward()
                return [loss.detach()] + [p.grad for p in net.parameters()] + [torch.cuda.get_rng_state()]
            for a, b in zip(run('0'), run('1')):
                self.assertTrue(torch.equal(a, b), method)

    def test_metis_replay_reuses_only_its_own_sketch(self):
        n = Qwen('quartet_ii', config=self.cfg, recompute=5).bfloat16()
        variants.install(n, 'metis')
        tokens = torch.arange(32).view(1, -1)
        def run(flag):
            n.zero_grad(set_to_none=True)
            torch.manual_seed(23)
            with patch.dict(os.environ, H200_VARIANT_FAST=flag), patch.object(
                    torch, 'svd_lowrank', wraps=torch.svd_lowrank) as svd:
                loss = n(tokens, tokens)
                loss.backward()
            return svd.call_count, [loss] + [p.grad for p in n.parameters()] + [torch.get_rng_state()]
        ref_calls, ref = run('0')
        calls, fast = run('1')
        self.assertEqual(ref_calls, 5*7*3)
        self.assertEqual(calls, 5*7*2)
        for a, b in zip(ref, fast):
            self.assertTrue(torch.equal(a, b))

    def test_recompute(self):
        cfg = Config(5,128,256,4,2,32,512,32)
        for variant in ('metis','chon'):
            net = Qwen('quartet_ii',config=cfg).bfloat16()
            variants.install(net,variant)
            tokens = torch.arange(32).view(1,-1)
            def run(n):
                net.recompute = n
                torch.manual_seed(42)
                net.zero_grad()
                loss = net(tokens,tokens)
                loss.backward()
                return [p.grad.clone() for p in net.parameters()]
            a,b = run(0),run(5)
            for i,j in zip(a,b):
                self.assertTrue(torch.isfinite(i).all())
                self.assertTrue(torch.equal(i,j))

    def test_gpt_bias_and_validation(self):
        cfg = ModelConfig(5,128,256,4,32,512,True,.02,.1)
        for variant in ('metis','chon'):
            net = LanguageModel(cfg, 'bf16')
            variants.install(net,variant)
            p = net.blocks[0].qkv
            x = torch.randn(2,32,128).bfloat16()
            p(x).float().mean().backward()
            self.assertIsNotNone(p.impl.bias.grad)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                self.assertTrue(torch.isfinite(p.eval()(x)).all())

    def test_launch(self):
        script = Path(__file__).resolve().parents[2]/'examples/qwen3_100.sh'
        for variant in ('chon','metis',''):
            env = dict(os.environ,RECIPE='qii',QII_VARIANT=variant,DATA_ROOT='/data',OUT='/run',
                       DRY_RUN='1',NNODES='2',GPUS_PER_NODE='8',NODE_RANK='0',MASTER_ADDR='node0')
            result = subprocess.check_output(['bash',script,'quick'],env=env,text=True)
            self.assertIn('--recipe quartet_ii', result)
            self.assertIn('--stop-after 50',result)
            if variant:
                self.assertIn('--qii-variant '+variant, result)
            else:
                self.assertNotIn('--qii-variant',result)
        env.update(RECIPE='bf16', QII_VARIANT='chon')
        self.assertNotEqual(subprocess.run(['bash',script,'quick'],env=env,capture_output=True).returncode,0)
