"""Export a synthetic Blackwell oracle using the original experiment's installed source tree.

Run inside the source training environment with its original PYTHONPATH (pair
run, sar_budget_search, its pydeps, production long directory, qii, dgrad,
Megatron and patched TE). QII_BALANCE_OUTPUT must be a separate temp directory.
No training checkpoint, private samples or model parameters are required.
"""
import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import pair_offset_wide as pair
    import direct_qii
    import qii_ops
    from megatron.core.extensions.fp4_outlier.fast_fprop import try_fast_select_quantize
    from megatron.core.extensions.fp4_outlier.split import OutlierRatio
    from megatron.core.extensions.fp4_outlier import gemm
    from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer

    torch.manual_seed(711)
    # CPU RNG lets us retain exactly the same BF16 inputs across GPU models.
    x = torch.randn(128,256).bfloat16().cuda()
    w = torch.randn(128,256).bfloat16().cuda() / 16
    g = torch.randn(128,128).bfloat16().cuda()
    x[::13,::61] *= 8
    q = NVFP4Quantizer(rowwise=True,columnwise=False,with_rht=False,
                       with_2d_quantization=False,stochastic_rounding=False,
                       with_random_sign_mask=False)
    act = try_fast_select_quantize(x, owner=SimpleNamespace(_main_nvfp4_quantizer=q), ratio=OutlierRatio(.003,.003,None,False),
                                   selection_method="normal_threshold",store_dense_main=True)
    assert act is not None
    p = q(w)
    before = {}
    for name, storage in [('x',act),('w',p)]:
        before[name+'_codes_before'] = storage._rowwise_data.clone()
        before[name+'_scales_before'] = storage._rowwise_scale_inv[:128,:16].clone()
        before[name+'_amax'] = storage._amax_rowwise.clone()
    pair.refit(x, act, activation=True)
    pair.refit(w, p, activation=False)
    wx = next(iter(pair.activation_cache.values()))
    ww, effective = pair.weight_cache[w.data_ptr()]
    dense = act.dense_main
    high = x - dense
    main, *_ = gemm.general_gemm(ww, wx, out_dtype=torch.bfloat16, use_split_accumulator=False)
    private = qii_ops.key(42,10000,0,1)
    h = qii_ops.hadamard(private,x.device)
    src = {'x':x,'weight':w,'grad':g,'dense':dense,'effective':effective,
           'xwide':wx.dequantize(dtype=torch.bfloat16),'wwide':ww.dequantize(dtype=torch.bfloat16),
           'forward':torch.addmm(main,high,w.T),'had_signs':h[0].sign()}
    for kind, a, b, transpose in [('dx',g,effective,False),('dw',g,x,True)]:
        left = direct_qii.quant(a,h,qii_ops.key(private,'gt' if transpose else 'g'),transpose=transpose)
        right = direct_qii.quant(b,h,qii_ops.key(private,'xt' if transpose else 'w'),transpose=True)
        out, *_ = gemm.general_gemm(qii_ops.te_storage(right),qii_ops.te_storage(left),
                                    out_dtype=torch.bfloat16, use_split_accumulator=False)
        src[kind] = out
        src[kind+'_left'] = qii_ops.decode(left).bfloat16()
        src[kind+'_right'] = qii_ops.decode(right).bfloat16()
    cpu = {k:v.detach().cpu() for k,v in {**src,**before}.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cpu, args.output)
    print("Synthetic oracle", hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
