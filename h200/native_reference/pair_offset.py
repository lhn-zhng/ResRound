"""One scalar correction per adjacent weight pair. Its contraction has half the original width."""
import json
import os
from pathlib import Path
import torch
import triton
import triton.language as tl
import sar_backward as sb
from joint_fit import _level,_codes
from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer
from transformer_engine.pytorch.tensor.storage.nvfp4_tensor_storage import NVFP4TensorStorage

SCOPE='all'
cache={}
scratch={}
quantizer=None
audits=set()

@triton.jit
def _signed(code):
    return tl.where(code<0,-1.,1.)*_level(tl.abs(code))

@triton.jit
def _decode(c):
    return tl.where(c>=8,-1.,1.)*_level(c&7)

@triton.jit
def _pair_fit(W,D,S,A,OFFSET,K:tl.constexpr,STR:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    s=tl.load(S+(i//(K//2))*STR+i%(K//2)//8).to(tl.uint8).to(tl.float8e4nv,bitcast=True).to(tl.float32)*(tl.load(A)/2688.)
    pair=tl.load(D+i).to(tl.int32)
    l=pair&15
    r=pair>>4
    ql=tl.where(l>=8,-1,1)*(l&7)
    qr=tl.where(r>=8,-1,1)*(r&7)
    w0=tl.load(W+2*i).to(tl.float32)
    w1=tl.load(W+2*i+1).to(tl.float32)
    best=tl.full((B,),float('inf'),tl.float32)
    bl=ql
    br=qr
    offset=tl.full((B,),0,tl.float32)
    for j in tl.static_range(9):
        il=j//3
        ir=j%3
        vl=tl.maximum(-7,tl.minimum(7,ql+tl.where(il==0,0,tl.where(il==1,-1,1))))
        vr=tl.maximum(-7,tl.minimum(7,qr+tl.where(ir==0,0,tl.where(ir==1,-1,1))))
        e0=w0-_signed(vl)*s
        e1=w1-_signed(vr)*s
        b=.5*(e0+e1)
        er=.25*(e0-e1)*(e0-e1)+.025*b*b
        take=er<best
        bl=tl.where(take,vl,bl)
        br=tl.where(take,vr,br)
        offset=tl.where(take,b,offset)
        best=tl.minimum(best,er)
    outl=tl.abs(bl)|((bl<0).to(tl.int32)<<3)
    outr=tl.abs(br)|((br<0).to(tl.int32)<<3)
    tl.store(D+i,(outl|(outr<<4)).to(tl.uint8))
    tl.store(OFFSET+i,offset)

@triton.jit
def _bf16_rne(v):
    bits=v.to(tl.uint32,bitcast=True)
    return ((bits+32767+((bits>>16)&1))&0xffff0000).to(tl.float32,bitcast=True)

@triton.jit
def _input(D,S,A,P,T,rows:tl.constexpr,K:tl.constexpr,STR:tl.constexpr,OSTR:tl.constexpr,B:tl.constexpr):
    gr=tl.program_id(0)*B+tl.arange(0,B)
    idx=gr[:,None]*16+tl.arange(0,16)[None,:]
    sc=tl.load(S+(idx//(K//2))*STR+idx%(K//2)//8).to(tl.uint8).to(tl.float8e4nv,bitcast=True).to(tl.float32)
    glob=tl.div_rn(tl.load(A),2688.)
    code=tl.load(D+idx).to(tl.int32)
    left=_bf16_rne(_decode(code&15)*(sc*glob))
    right=_bf16_rne(_decode(code>>4)*(sc*glob))
    v=left+right
    base=tl.maximum(2.*glob,1.e-35)
    val=tl.minimum(448.,tl.div_rn(tl.max(tl.abs(v),axis=1),6.*base))
    exp=((val.to(tl.int32,bitcast=True)>>23)&255)-127
    unit=((tl.maximum(-9,exp-3)+127)<<23).to(tl.float32,bitcast=True)
    fraction=val/unit
    floor=tl.floor(fraction).to(tl.int32)
    remainder=fraction-floor
    rounded=floor+((remainder>.5)|((remainder==.5)&((floor&1)!=0))).to(tl.int32)
    bits=tl.minimum(126,rounded+tl.maximum(0,(exp+6)*8)).to(tl.uint8)
    s=bits.to(tl.float8e4nv,bitcast=True).to(tl.float32)*base
    c=_codes(tl.div_rn(tl.abs(v),tl.maximum(s[:,None],1.e-35))).to(tl.uint8)|((v<0).to(tl.uint8)<<3)
    lo,hi=tl.split(tl.reshape(c,(B,8,2)))
    tl.store(P+gr[:,None]*8+tl.arange(0,8)[None,:],lo|(hi<<4))
    tl.store(T+(gr//(K//32))*OSTR+gr%(K//32),bits)

@torch.compile(fullgraph=True,dynamic=False)
def reconstruct(main,b):
    return (main.reshape(b.shape[0],b.shape[1],2).float()+b.float()[:,:,None]).bfloat16().reshape_as(main)

def selected(shape):
    return True

def prepare(w,packed):
    global quantizer
    n,k=w.shape
    assert k%64==0 and w.is_contiguous() and packed._rowwise_data.is_contiguous() and n*k%512==0
    if quantizer is None:
        with torch.random.fork_rng(devices=[w.device.index]):
            quantizer=NVFP4Quantizer(rowwise=True,columnwise=False,with_rht=False,with_2d_quantization=False,stochastic_rounding=False,with_random_sign_mask=False)
    off=torch.empty((n,k//2),device=w.device,dtype=torch.bfloat16)
    key=('w',n,k)
    reference=audit_weight(w,packed) if key not in audits else None
    _pair_fit[(n*k//512,)](w,packed._rowwise_data,packed._rowwise_scale_inv,packed._amax_rowwise,off,k,packed._rowwise_scale_inv.stride(0),256)
    q=quantizer(off)
    main=packed.dequantize(dtype=torch.bfloat16)
    decoded=q.dequantize(dtype=torch.bfloat16)
    combined=reconstruct(main,decoded)
    if reference is not None:
        mainref,offref=reference
        raw_main=main[:2].float().cpu()
        raw_off=off[:2].float().cpu()
        main_err=float((raw_main-mainref).norm()/w[:2].float().norm().item())
        off_err=float((raw_off-offref.bfloat16().float()).norm()/w[:2].float().norm().item())
        assert max(main_err,off_err)<.005,(main_err,off_err)
        record('weight',(n,k),max(main_err,off_err))
        audits.add(key)
    cache[w.data_ptr()]=(q,combined)
    sb.COUNTS['pair_offset_weights']+=1

def get(state):
    return cache[state['w'].data_ptr()]

def compress(x,shape):
    t,k=shape
    assert k%64==0 and t*k%1024==0
    d=x._rowwise_data
    skey=(t,k,d.device,torch.cuda.current_stream(d.device).cuda_stream)
    if skey not in scratch:
        pdata=torch.empty((t,k//4),device=d.device,dtype=torch.uint8)
        ps=torch.empty((t,k//32),device=d.device,dtype=torch.uint8)
        scratch[skey]=(pdata,ps)
    pdata,ps=scratch[skey]
    _input[(t*k//1024,)](d,x._rowwise_scale_inv,x._amax_rowwise,pdata,ps,t,k,x._rowwise_scale_inv.stride(0),ps.stride(0),32)
    q=NVFP4TensorStorage(rowwise_data=pdata,rowwise_scale_inv=ps,columnwise_data=None,columnwise_scale_inv=None,amax_rowwise=x._amax_rowwise*2.,amax_columnwise=None,fp4_dtype=quantizer.dtype,quantizer=quantizer)
    if ('x',t,k) not in audits:
        record('input',(t,k),audit_input(q,x,k))
        audits.add(('x',t,k))
    sb.COUNTS['pair_offset_inputs']+=1
    return q

def fields(q):
    return q._rowwise_data,q._rowwise_scale_inv

def audit_weight(w,p):
    from pair_contrast_screen import fit
    # Independent FP32 fit on actual pre-change codes, preserving the BF16 rounding used in capture.
    ww=w[:2].detach().cpu().float()
    q=p.dequantize(dtype=torch.bfloat16)[:2].detach().cpu().float()
    k=w.shape[1]
    sc=p._rowwise_scale_inv[:2,:k//16].cpu().contiguous().view(torch.float8_e4m3fn).float()*float(p._amax_rowwise/2688.)
    return fit(ww,q,sc,.025)

def audit_input(q,x,k):
    raw=x.dequantize(dtype=torch.bfloat16)[:4].float().cpu()
    t=(raw[:,::2]+raw[:,1::2]).reshape(4,-1,16)
    scale=2*float(x._amax_rowwise)/2688.
    s=(t.abs().amax(-1,keepdim=True)/(6*scale)).clamp(0,448).to(torch.float8_e4m3fn).float()*scale
    from short_offset_screen import nearest
    ref=nearest(t,s).reshape(4,k//2)
    result=q.dequantize(dtype=torch.bfloat16)[:4].float().cpu()
    relative=float((ref-result).norm()/ref.norm().clamp_min(1e-30))
    assert relative<.002,relative
    return relative

def record(kind,shape,value):
    dest=Path(os.environ['QII_BALANCE_OUTPUT'])/f'offset_audit_rank{os.environ["RANK"]}.jsonl'
    with dest.open('a') as f:print(json.dumps(dict(kind=kind,shape=shape,relative=value)),file=f)
