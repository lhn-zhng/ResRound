"""CPU/CUDA numerical acceptance. Run with python -m h200.tests.test_core --device cuda."""
import argparse
import json
from pathlib import Path
import unittest

import torch

from h200.recipes.core import (
    _ABLATION, _codes, _eden, _key, _rotate, linear, quantize, set_rounding_counter,
    shared_weights, split_sar,
)


def compare_native(device):
    fixture = Path(__file__).with_name("fixtures") / "blackwell_pair.pt"
    f = torch.load(fixture, map_location=device, weights_only=True)
    x, w, g = f['x'], f['weight'], f['grad']
    dense, _ = split_sar(x)
    qx = quantize(dense,radius=1,protect_zero=True)
    qw = quantize(w,radius=3)
    main,tail,effective = shared_weights(w,qw)
    short = quantize(.5*(qx.value[:,::2].float()+qx.value[:,1::2].float()),
                     global_scale=qx.global_scale)
    observed = {'dense':dense, 'effective':effective, 'xwide':torch.cat((qx.value,short.value),1),
                'wwide':torch.cat((main,tail),1)}
    seed = _key(42,10000,0,1)
    for name,tensor,key in [('dx_left',g,'g'),('dx_right',f['effective'].T,'w'),
                            ('dw_left',g.T,'gt'),('dw_right',x.T,'xt')]:
        observed[name] = _eden(_rotate(tensor,f['had_signs']),_key(seed,key))
    # The parameters and inputs deliberately have different public dtypes.
    x = x.detach().requires_grad_()
    w = w.detach().float().requires_grad_()
    set_rounding_counter(0)
    y = linear(x,w,None,'shared_residual','qkv')
    y.backward(g)
    observed.update(forward=y, dx=x.grad, dw=w.grad)
    result = {}
    for key,observed_value in observed.items():
        a,b = observed_value.detach().float(),f[key].float()
        rel = float((a-b).norm()/b.norm().clamp_min(1e-30))
        mismatches = int((a!=b).sum())
        result[key] = dict(relative_l2=rel, mismatches=mismatches, elements=b.numel())
    return result


def assert_close_native(report):
    # The replay fixture checks intermediate payloads strictly. One last-place
    # accumulator change across PyTorch versions may cross a decision boundary.
    for key, entry in report.items():
        if key in ('forward','dx','dw'):
            assert entry['relative_l2'] < .01, (key,entry)
        elif key == 'dense':
            assert entry['mismatches'] == 0, (key,entry)
        else:
            assert entry['relative_l2'] < .003 and entry['mismatches'] <= .002*entry['elements'], (key,entry)


class CoreTests(unittest.TestCase):
    def test_source_native_fixture(self):
        assert_close_native(compare_native('cpu'))

    def test_e2m1_even_midpoints(self):
        x = torch.tensor([.25,.75,1.25,1.75,2.5,3.5,5.])
        torch.testing.assert_close(_codes(x),torch.tensor([0,2,2,4,4,6,6],dtype=torch.int8))
        torch.testing.assert_close(_codes(-x),-_codes(x))

    def test_recipe_backward_and_shape(self):
        torch.manual_seed(39)
        recipes = ['bf16','nvfp4','sar','quartet_ii','strong_no_residual','dense_residual',
                   'shared_residual',*_ABLATION]
        for recipe in recipes:
            x = torch.randn(2,13,64,requires_grad=True)
            w = torch.randn(96,64,requires_grad=True)
            bias = torch.zeros(96,requires_grad=True)
            y = linear(x,w,bias,recipe,'fc1')
            y.float().square().mean().backward()
            self.assertEqual(y.shape,(2,13,96))
            for param in (x,w,bias):
                self.assertTrue(torch.isfinite(param.grad).all(),recipe)

    def test_zero_tensor(self):
        x = torch.zeros(5,32)
        for tile in (1,16):
            assert quantize(x,tile=tile).value.count_nonzero()==0
        for recipe in ('strong_no_residual','shared_residual','dense_residual'):
            y=linear(x.requires_grad_(),x.detach().clone().requires_grad_(),None,recipe,'fc1')
            assert y.count_nonzero()==0
            y.float().sum().backward()
            assert x.grad.isfinite().all()


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    report = compare_native(args.parse_args().device)
    print(json.dumps(report,indent=2))
    assert_close_native(report)
