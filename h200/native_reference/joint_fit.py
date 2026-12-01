"""Refit only the rowwise FP4 weight payload consumed by SAR fprop and Quartet-II dX."""
import triton
import triton.language as tl

@triton.jit
def _codes(x):
    return ((x>.25).to(tl.int32)+(x>=.75).to(tl.int32)+(x>1.25).to(tl.int32)
            +(x>=1.75).to(tl.int32)+(x>2.5).to(tl.int32)+(x>=3.5).to(tl.int32)
            +(x>5.).to(tl.int32))

@triton.jit
def _level(c):
    return tl.where(c<=4,.5*c,tl.where(c==5,3.,tl.where(c==6,4.,6.)))

@triton.jit
def _fit(W, DATA, S, AMAX, G:tl.constexpr, STRIDE:tl.constexpr, B:tl.constexpr, ACT:tl.constexpr):
    group=tl.program_id(0)*B+tl.arange(0,B)
    lane=tl.arange(0,16)
    loc=group[:,None]*16+lane[None,:]
    w=tl.load(W+loc).to(tl.float32)
    mag=tl.abs(w)
    addr=group//G*STRIDE+group%G
    s0=tl.load(S+addr).to(tl.int32)
    global_scale=tl.load(AMAX)/2688.
    packed=tl.load(DATA+loc//2)
    best_code=(packed>>(4*(lane[None,:]%2)))&7
    if ACT:
        # Protected SAR entries already have a zero dense code. Keep every such code zero.
        mag=tl.where(best_code!=0,mag,0.)
    best_s=s0
    scale=s0.to(tl.uint8).to(tl.float8e4nv,bitcast=True).to(tl.float32)*global_scale
    err=mag-_level(best_code)*scale[:,None]
    best_err=tl.sum(err*err,1)
    for offset in tl.static_range(-3,4):
        if offset!=0 and (not ACT or (offset>=-1 and offset<=1)):
            s=tl.minimum(126,tl.maximum(1,s0+offset))
            scale=s.to(tl.uint8).to(tl.float8e4nv,bitcast=True).to(tl.float32)*global_scale
            code=_codes(mag/tl.maximum(scale[:,None],1.e-30))
            err=mag-_level(code)*scale[:,None]
            loss=tl.sum(err*err,1)
            take=loss<best_err
            best_err=tl.minimum(best_err,loss)
            best_s=tl.where(take,s,best_s)
            best_code=tl.where(take[:,None],code,best_code).to(tl.uint8)
    codes=best_code|((w<0).to(tl.uint8)<<3)
    lo,hi=tl.split(tl.reshape(codes,(B,8,2)))
    tl.store(DATA+group[:,None]*8+tl.arange(0,8)[None,:],lo|(hi<<4))
    tl.store(S+addr,best_s.to(tl.uint8))

def refit(tensor,packed,activation=False):
    w=tensor.view(-1,tensor.shape[-1])
    rows,cols=w.shape
    assert w.is_contiguous() and cols%16==0 and w.numel()%(32*16)==0
    data,scales=packed._rowwise_data,packed._rowwise_scale_inv
    assert data.is_contiguous() and data.shape==(rows,cols//2) and scales.stride(1)==1
    _fit[(w.numel()//512,)](w,data,scales,packed._amax_rowwise,cols//16,scales.stride(0),32,activation)
    return packed
