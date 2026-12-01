"""SAR forward with weight residual; full-input Quartet-II backward, no SAR backward corrections."""
import os
import json
from pathlib import Path
import residual_weight as rw
import torch
import sar_backward as sb
from megatron.core.extensions.fp4_outlier.storage import make_primary_nvfp4_storage
from qii_ops import quant,te_storage,hadamard,key

def wrap(original):
    def gemm(a,b,*args,**kwargs):
        state=sb.ACTIVE.get()
        if state is None or not state['enabled']:return original(a,b,*args,**kwargs)
        role='fprop' if not kwargs.get('grad',False) else {'NN':'dgrad','NT':'wgrad'}[kwargs['layout']]
        sb.COUNTS[role+'_seen']+=1
        if role=='fprop':
            if getattr(b,'fast_fprop_select_quant_backend',None) is not None:sb.COUNTS['fast_fprop_seen']+=1
            if state['candidate']:
                state['xq']=make_primary_nvfp4_storage(b,use_rowwise=True,use_columnwise=False)
                state['shape']=b.logical_2d_shape()
                assert tuple(state['x_raw'].shape)==tuple(state['shape'])
                sb.COUNTS['saved_forward']+=1
                if sb.COUNTS['fprop_seen']<=96:
                    n=b.outlier_valid_count()
                    if n:
                        indices=b.outlier_flat_indices[:n].long()
                        assert torch.equal(state['x_raw'].flatten()[indices],b.outlier_values[:n])
                    sb.COUNTS['raw_protected_audits']+=1
                state['w_forward']=make_primary_nvfp4_storage(a,use_rowwise=True,use_columnwise=False)
            result=original(a,b,*args,**kwargs)
            if state['candidate'] and rw.selected(tuple(state['w'].shape)):
                qr, combined=rw.get(state)
                state['w_combined']=combined
                out=kwargs.get('out')
                if out is None:out=result[0]
                assert out.is_contiguous()
                out=out.view(-1,out.shape[-1])
                assert tuple(out.shape)==(state['shape'][0],state['w'].shape[0])
                assert kwargs.get('extra_output') is None and kwargs.get('quantization_params') is None
                audit=sb.COUNTS['fprop_seen']<=96
                if audit:
                    rid=torch.linspace(0,out.shape[0]-1,32,device=out.device).long()
                    cid=torch.linspace(0,out.shape[1]-1,64,device=out.device).long()
                    before=out[rid[:,None],cid[None,:]].clone().float()
                original(qr,state['xq'],out_dtype=out.dtype,layout='TN',out=out,accumulate=True,beta=1.)
                if audit:
                    x=state['xq'].dequantize(dtype=torch.bfloat16)[rid].float()
                    r=qr.dequantize(dtype=torch.bfloat16)[cid].float()
                    saved=torch.backends.cuda.matmul.allow_tf32
                    torch.backends.cuda.matmul.allow_tf32=False
                    reference=before+x@r.T
                    torch.backends.cuda.matmul.allow_tf32=saved
                    actual=out[rid[:,None],cid[None,:]].float()
                    err=float((actual-reference).norm()/reference.norm().clamp_min(1e-30))
                    assert err<.01,err
                    row=dict(index=sb.COUNTS['fprop_seen']-1,shape=list(state['w'].shape),native_add_relative_error=err)
                    with Path(__file__).with_name('forward_audit_rank'+os.environ['RANK']+'.jsonl').open('a') as f:
                        f.write(json.dumps(row)+'\n')
                sb.COUNTS['residual_forward']+=1
            return result
        if not state['candidate']:return original(a,b,*args,**kwargs)
        assert kwargs.get('quantization_params') is None and kwargs.get('ub') is None
        assert kwargs.get('bias') is None and kwargs.get('extra_output') is None
        assert state['g'].dtype==torch.bfloat16 and state['g'].is_contiguous()
        g=state['g']
        if role=='dgrad':
            private=key(42,10000,os.environ.get('RANK','0'),sb.COUNTS['dgrad_seen']+int(os.environ['PAIR_START'])*768)
            state['private']=private;state['h']=hadamard(private,g.device)
            lhs=quant(g,state['h'],key(private,'g'))
            w=state['w_combined'] if 'w_combined' in state else state['w_forward'].dequantize(dtype=torch.bfloat16).contiguous()
            rhs=quant(w,state['h'],key(private,'w'),transpose=True)
        else:
            private=state['private']
            lhs=quant(g,state['h'],key(private,'gt'),transpose=True)
            x=state['x_raw']
            sb.COUNTS['raw_wgrad_used']+=1
            rhs=quant(x,state['h'],key(private,'xt'),transpose=True)
        # Both tensors are now rowwise (M,K)/(N,K); TN means lhs @ rhs.T.
        call=dict(kwargs);call['layout']='TN'
        result=original(te_storage(rhs),te_storage(lhs),*args,**call)
        sb.COUNTS['uncorrected_'+role]+=1
        sb.COUNTS[role+'_replaced']+=1
        sb.COUNTS['mseden_operands']+=2
        return result
    return gemm

def install():
    sb.configure('consistent')
    assert not sb.INSTALLED
    sb._wrap_gemm=wrap
    sb.install()
