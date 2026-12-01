"""Fit the main weight and its half-width correction in the existing row16 quantization pass."""
import torch
import triton
import triton.language as tl
from joint_fit import _codes,_level
import pair_offset as reference
from pair_offset import _signed,_bf16_rne
import sar_backward as sb
from transformer_engine.pytorch.tensor.storage.nvfp4_tensor_storage import NVFP4TensorStorage

SCOPE='all'
activation_cache={}
weight_cache={}
audited=set()

@triton.jit
def _pack(values,glob,B:tl.constexpr):
    # GPU native FP8 conversion uses round-to-nearest-even.
    step=tl.minimum(448.,tl.div_rn(tl.max(tl.abs(values),1),6.*tl.maximum(glob,1.e-35))).to(tl.float8e4nv)
    scale=step.to(tl.float32)*glob
    c=_codes(tl.div_rn(tl.abs(values),tl.maximum(scale[:,None],1.e-35))).to(tl.uint8)
    scode=c|((values<0.).to(tl.uint8)<<3)
    l,r=tl.split(tl.reshape(scode,(B//2,8,2)))
    quant=(_signed(tl.where(values<0.,-c.to(tl.int32),c.to(tl.int32)))*scale[:,None]).to(tl.bfloat16).to(tl.float32)
    return l|(r<<4),step.to(tl.uint8,bitcast=True),quant

@triton.jit
def _fit(W,D,S,A,P,T,OUT,AX,G:tl.constexpr,STR:tl.constexpr,OSTR:tl.constexpr,B:tl.constexpr,ACT:tl.constexpr):
    group=tl.program_id(0)*B+tl.arange(0,B)
    lane=tl.arange(0,16)
    loc=group[:,None]*16+lane[None,:]
    w=tl.load(W+loc).to(tl.float32)
    mag=tl.abs(w)
    addr=(group//G)*STR+group%G
    s0=tl.load(S+addr).to(tl.int32)
    glob=tl.load(A)/2688.
    packed=tl.load(D+loc//2)
    base=((packed>>(4*(lane[None,:]%2)))&7).to(tl.uint8)
    if ACT:mag=tl.where(base!=0,mag,0.)
    best_s=s0
    scale=s0.to(tl.uint8).to(tl.float8e4nv,bitcast=True).to(tl.float32)*glob
    err=mag-_level(base)*scale[:,None]
    best_err=tl.sum(err*err,1)
    for off in tl.static_range(-3,4):
        if off!=0 and (not ACT or (off>=-1 and off<=1)):
            current=tl.maximum(1,tl.minimum(126,s0+off))
            scale=current.to(tl.uint8).to(tl.float8e4nv,bitcast=True).to(tl.float32)*glob
            code=_codes(mag/tl.maximum(scale[:,None],1.e-30))
            diff=mag-_level(code)*scale[:,None]
            err=tl.sum(diff*diff,1)
            take=err<best_err
            best_s=tl.where(take,current,best_s)
            base=tl.where(take[:,None],code,base).to(tl.uint8)
            best_err=tl.minimum(best_err,err)
    glob=tl.load(A)*(1./2688.)
    scale=best_s.to(tl.uint8).to(tl.float8e4nv,bitcast=True).to(tl.float32)*glob
    c=tl.where(w<0.,-base.to(tl.int32),base.to(tl.int32))
    if ACT:
        # Preserve sign bits and codes of the original joint fitter, including protected zeros.
        codes=base|((w<0.).to(tl.uint8)<<3)
        a,b=tl.split(tl.reshape((_signed(c)*scale[:,None]).to(tl.bfloat16).to(tl.float32),(B,8,2)))
        values=tl.reshape(a+b,(B//2,16))
        short,sc,_=_pack(.5*values,glob,B)
        
    else:
        l,r=tl.split(tl.reshape(c,(B,8,2)))
        wl,wr=tl.split(tl.reshape(w,(B,8,2)))
        best=tl.full((B,8),float('inf'),tl.float32)
        bl=l
        br=r
        offset=tl.full((B,8),0,tl.float32)
        for j in tl.static_range(9):
            il=j//3
            ir=j%3
            la=tl.maximum(-7,tl.minimum(7,l+tl.where(il==0,0,tl.where(il==1,-1,1))))
            ra=tl.maximum(-7,tl.minimum(7,r+tl.where(ir==0,0,tl.where(ir==1,-1,1))))
            el=wl-_signed(la)*scale[:,None]
            er=wr-_signed(ra)*scale[:,None]
            bb=.5*(el+er)
            d=el-er
            error=.25*d*d+.025*bb*bb
            win=error<best
            bl=tl.where(win,la,bl)
            br=tl.where(win,ra,br)
            offset=tl.where(win,bb,offset)
            best=tl.minimum(best,error)
        c=tl.reshape(tl.join(bl,br),(B,16))
        codes=(tl.abs(c)|((c<0).to(tl.int32)<<3)).to(tl.uint8)
        values=tl.reshape(offset.to(tl.bfloat16).to(tl.float32),(B//2,16))
        short,sc,decoded=_pack(2.*values,glob,B)
        dd=.5*tl.reshape(decoded,(B,8))
        shared=tl.reshape(tl.join(dd,dd),(B,16))
        main=(_signed(c)*scale[:,None]).to(tl.bfloat16).to(tl.float32)
        tl.store(OUT+loc,(main+shared).to(tl.bfloat16))
    lo,hi=tl.split(tl.reshape(codes,(B,8,2)))
    tl.store(D+group[:,None]*8+tl.arange(0,8)[None,:],lo|(hi<<4))
    tl.store(S+addr,best_s.to(tl.uint8))
    sg=tl.program_id(0)*(B//2)+tl.arange(0,B//2)
    wide_k=G*12
    tl.store(P+(group//G)[:,None]*wide_k+(group%G)[:,None]*8+tl.arange(0,8)[None,:],lo|(hi<<4))
    tl.store(T+(group//G)*OSTR+group%G,best_s.to(tl.uint8))
    tl.store(P+(sg//(G//2))[:,None]*wide_k+G*8+(sg%(G//2))[:,None]*8+tl.arange(0,8)[None,:],short)
    tl.store(T+(sg//(G//2))*OSTR+G+sg%(G//2),sc)

def _new(p,t,k,activation):
    dev=p._rowwise_data.device
    if reference.quantizer is None:
        with torch.random.fork_rng(devices=[dev.index]):
            reference.quantizer=reference.NVFP4Quantizer(rowwise=True,columnwise=False,with_rht=False,
                with_2d_quantization=False,stochastic_rounding=False,with_random_sign_mask=False)
    data=torch.empty((t,3*k//4),device=dev,dtype=torch.uint8)
    scales=torch.empty((t,3*k//32),device=dev,dtype=torch.uint8)
    ax=p._amax_rowwise
    return NVFP4TensorStorage(rowwise_data=data,rowwise_scale_inv=scales,columnwise_data=None,columnwise_scale_inv=None,
        amax_rowwise=ax,amax_columnwise=None,fp4_dtype=reference.quantizer.dtype,quantizer=reference.quantizer)

def refit(tensor,p,activation=False):
    w=tensor.reshape(-1,tensor.shape[-1])
    t,k=w.shape
    assert w.is_contiguous() and t*k%512==0 and k%64==0
    shape=(t,k)
    if activation:
        key=(shape,w.device,torch.cuda.current_stream(w.device).cuda_stream)
        if key not in activation_cache:activation_cache[key]=_new(p,t,k,True)
        q=activation_cache[key]
        q._amax_rowwise=p._amax_rowwise
        combined=w
    else:
        # Weight buffers survive across microbatches. TE may replace the tensor-global scale on refresh.
        key=w.data_ptr()
        if key not in weight_cache:weight_cache[key]=(_new(p,t,k,False),torch.empty_like(w))
        q,combined=weight_cache[key]
        q._amax_rowwise=p._amax_rowwise
    audit=(activation,shape) not in audited
    if audit:
        from joint_fit import refit as native
        a=p._rowwise_data[:2].clone()
        b=p._rowwise_scale_inv[:2].clone()
        class Part:pass
        z=Part();z._rowwise_data=a;z._rowwise_scale_inv=b;z._amax_rowwise=p._amax_rowwise
        native(w[:2],z,activation)
    _fit[(t*k//512,)](w,p._rowwise_data,p._rowwise_scale_inv,p._amax_rowwise,q._rowwise_data,q._rowwise_scale_inv,
                     combined,q._amax_rowwise,k//16,p._rowwise_scale_inv.stride(0),q._rowwise_scale_inv.stride(0),32,activation)
    if audit:
        if activation:
            assert torch.equal(a,p._rowwise_data[:2]) and torch.equal(b[:,:k//16],p._rowwise_scale_inv[:2,:k//16])
        else:
            import pair_contrast_screen as ref
            from short_offset_screen import nearest
            lut=torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6])
            a=a.cpu();c=torch.stack((a&15,a>>4),2).flatten(1).long()
            scales=b[:,:k//16].cpu().contiguous().view(torch.float8_e4m3fn).float()*float(p._amax_rowwise/2688.)
            before=(lut[c]*scales.repeat_interleave(16,1)).bfloat16().float()
            ww=w[:2].cpu().float()
            main,off=ref.fit(ww,before,scales,.025)
            actual=p.dequantize(dtype=torch.bfloat16)[:2].cpu().float()
            scale=float(p._amax_rowwise/2688.)
            v=2*off.bfloat16().float().reshape(2,-1,16)
            ss=(v.abs().amax(-1,keepdim=True)/(6*scale)).clamp(0,448).to(torch.float8_e4m3fn).float()*scale
            expected=nearest(v,ss).reshape(2,-1)
            wide=q.dequantize(dtype=torch.bfloat16)[:2].cpu().float()
            assert torch.equal(wide[:,:k],actual)
            de=wide[:,k:]
            combined_ref=(actual+.5*de.repeat_interleave(2,1)).bfloat16()
            assert torch.equal(combined[:2].cpu(),combined_ref)
            e=max(float((actual-main).norm()/ww.norm()),float((de-expected).norm()/ww.norm()))
            assert e<.005,e
            reference.record('weight',shape,e)
        audited.add((activation,shape))
    if not activation:sb.COUNTS['pair_offset_weights']+=1
    return p

def selected(shape):return True
def prepare(w,p):pass
def get(state):return weight_cache[state['w'].data_ptr()]

def install_wide():
    from megatron.core.extensions.fp4_outlier import gemm
    def wide_main(*,qresult_x,qresult_w,out_dtype,use_split_accumulator):
        state=sb.ACTIVE.get()
        t,k=state['shape']
        dev=state['x_raw'].device
        wx=activation_cache[((t,k),dev,torch.cuda.current_stream(dev).cuda_stream)]
        ww,state['w_combined']=get(state)
        result,*_=gemm.general_gemm(ww,wx,out_dtype=out_dtype,use_split_accumulator=use_split_accumulator)
        shape=(t,k,ww._rowwise_data.shape[0])
        if shape not in audits_main:
            from short_offset_screen import nearest
            # Audit both packed regions before comparing a sampled full dot product.
            xx=wx.dequantize(dtype=torch.bfloat16)[:12].float()
            wt=ww.dequantize(dtype=torch.bfloat16)[:40].float()
            primary=state['xq'].dequantize(dtype=torch.bfloat16)[:12].float()
            assert torch.equal(xx[:,:k],primary)
            v=.5*(primary[:,0::2]+primary[:,1::2]).cpu().reshape(12,-1,16)
            glob=float(wx._amax_rowwise/2688.)
            import numpy as np
            maxima=v.abs().amax(-1,keepdim=True).numpy()
            ratio=torch.from_numpy(np.divide(maxima,np.float32(6*glob)))
            sc=ratio.clamp(0,448).to(torch.float8_e4m3fn).float()*glob
            expected=nearest(v,sc).flatten(1)
            actual_x=xx[:,k:].cpu()
            if not torch.equal(expected,actual_x):
                bad=(expected!=actual_x).nonzero()
                ii,jj=bad[0].tolist()
                grp=jj//16
                ref_sc=float(sc[ii,grp,0])
                got_sc=float(wx._rowwise_scale_inv[ii,k//16+grp].view(torch.float8_e4m3fn).float()*glob)
                xg=pval=state['xq']._rowwise_scale_inv[ii,(2*jj)//16].view(torch.float8_e4m3fn).float().item()
                raise AssertionError(dict(shape=shape,relative=float((expected-actual_x).norm()/expected.norm()),mismatches=len(bad),first=(ii,jj),
                    primary_pair=primary[ii,2*jj:2*jj+2].cpu().tolist(),input_group=v[ii,grp].tolist(),ref_scale=ref_sc,got_scale=got_sc,
                    source_micro_scale=xg,glob=glob,expected=float(expected[ii,jj]),actual=float(actual_x[ii,jj])))
            old=torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32=False
            ref=xx@wt.T
            torch.backends.cuda.matmul.allow_tf32=old
            actual=result.reshape(t,-1)[:12,:40].float()
            error=float((actual-ref).norm()/ref.norm().clamp_min(1e-30))
            assert error<.008,error
            reference.record('wide_main',shape,error)
            audits_main.add(shape)
        sb.COUNTS['pair_offset_inputs']+=1
        sb.COUNTS['pair_offset_forward']+=1
        return result
    gemm.run_fprop_input_outlier_qgemm=wide_main
audits_main=set()
