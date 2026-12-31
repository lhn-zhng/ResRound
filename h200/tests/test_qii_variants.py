import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from h200.model import LanguageModel, ModelConfig
from h200.qwen_model import Config, Qwen
from h200.recipes import qii_variants as variants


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
        y.float().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        for layer in net.layers[1:]:
            for field in ('qkv','proj','fc1','fc2'):
                self.assertEqual(getattr(layer,field).recipe,'bf16')
        self.assertTrue(torch.equal(p.eval()(x),ref))

    def test_metis_gradients_without_encoding(self):
        # Remove rounding to test all five matrix derivatives exactly.
        x,w,u,s,v = [torch.randn(*shape,dtype=torch.float64,requires_grad=True) for shape in
                     [(2,4,16),(32,16),(32,3),(3,3),(3,16)]]
        with patch.object(variants,'_q',lambda t, **kw:t), patch.object(variants,'_dynamic',lambda t:t):
            y = variants._Metis.apply(x,w,u,s,v)
            ref = F.linear(x,w+u@s@v)
            torch.testing.assert_close(y,ref)
            d = torch.randn_like(y)
            args = x,w,u,s,v
            for a,b in zip(torch.autograd.grad(y,args,d),torch.autograd.grad(ref,args,d)):
                torch.testing.assert_close(a,b)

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
