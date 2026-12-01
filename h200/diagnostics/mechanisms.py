"""Common-NVFP4 numerical adaptations, deliberately not optimized timing replicas."""
import math
from functools import lru_cache
import torch
import torch.nn.functional as F


@lru_cache(maxsize=16)
def _normal_threshold(rho):
    return math.sqrt(2) * torch.erfinv(torch.tensor(1-rho, dtype=torch.float64, device="cpu")).item()


def normal_mask(x, rho=0.003):
    xf = x.float()
    z = _normal_threshold(rho)
    return (xf-xf.mean()).abs() >= xf.std(unbiased=False)*z


def occ_split(x, target_nnz, *, bounds=True):
    """Symmetric empirical tail probabilities; report BF16 boundary ties explicitly."""
    flat = x.float().flatten()
    if target_nnz == 0:
        limits = {'low':float(flat.min()),'high':float(flat.max())} if bounds else {}
        return x.clone(), torch.zeros_like(x,dtype=torch.float32), limits
    tail = max(1, min(flat.numel()//2-1, int(round(target_nnz/2))))
    low = flat.kthvalue(tail+1).values
    high = flat.kthvalue(flat.numel()-tail).values
    dense = x.clamp(min=low.to(x.dtype), max=high.to(x.dtype))
    residual = x.float()-dense.float()
    limits = {'low':float(low),'high':float(high),'tail_target':tail} if bounds else {}
    return dense, residual, limits


def hcp_score(x, w, xq, wq):
    return (x.float()-xq.float()).abs().mean(0)+(w.float()-wq.float()).abs().mean(0)


def hcp_correction(x, w, xq, wq, idx, variant='full'):
    # In row-major notation: output = X W^T.
    # Full = Eq.33: restore the exact selected-channel contribution.
    a,b=x[:,idx].float(),w[:,idx].float()
    aq,bq=xq[:,idx].float(),wq[:,idx].float()
    if variant == 'full':
        return a@b.T-aq@bq.T
    ra,rb=a-aq,b-bq
    if variant == 'alg1_linear':
        # Algorithm 1's appended pairs after a quantized base: two linear terms.
        return ra@bq.T+aq@rb.T
    if variant == 'o2_minus':
        # Appendix Eq.32's sign and interaction-only interpretation.
        return -(ra@rb.T)
    if variant == 'o2_plus':
        # Appendix Eqs.28-31's concatenation/positive interaction interpretation.
        return ra@rb.T
    raise ValueError(variant)


def _sparse_product(residual, w, weight_t):
    idx = residual.nonzero(as_tuple=False).T
    nnz = idx.shape[1]
    if not nnz:
        return torch.zeros(residual.shape[0], w.shape[0], device=w.device, dtype=torch.float32), nnz
    values = residual[idx[0],idx[1]].float()
    # nonzero returns unique indices in row-major lexicographic order.
    sparse = torch.sparse_coo_tensor(idx, values, residual.shape, device=w.device, is_coalesced=True)
    result = torch.sparse.mm(sparse, w.float().T.contiguous() if weight_t is None else weight_t)
    return result, nnz


def sparse_mm(residual, w):
    return _sparse_product(residual, w, None)[0]


class QuantizedLinear:
    """NVFP4 diagnostic projection, with optional caches for immutable frozen weights."""

    def __init__(self, w, *, fixed_weights=False):
        from ..recipes.core import quantize
        self.quantize = quantize
        self.w = w.contiguous()
        weight_bf16 = quantize(w, tile=16, metadata=False).value
        # The default API exposes the historical FP32 payload; the fixed-weight
        # suite reuses the source BF16 codes for GEMM and widens selected slices.
        self.wq = weight_bf16 if fixed_weights else weight_bf16.float()
        self._weight_bf16 = weight_bf16 if fixed_weights else None
        self._weight_error = None
        self._sparse_weight_t = None
        self.cached_ranking = None

    def quant(self, x):
        return self.quantize(x, metadata=False).value

    def gemm(self, qx):
        weight = self._weight_bf16 if self._weight_bf16 is not None else self.wq.bfloat16()
        return F.linear(qx.bfloat16(), weight).float()

    def _rank(self, x, xq):
        if self._weight_bf16 is None:
            return torch.argsort(hcp_score(x, self.w, xq, self.wq), descending=True)
        if self._weight_error is None:
            self._weight_error = (self.w.float() - self.wq).abs().mean(0)
        score = (x.float() - xq.float()).abs().mean(0) + self._weight_error
        return torch.argsort(score, descending=True)

    def calibrate(self, x):
        self.cached_ranking = self._rank(x, self.quant(x))

    def run(self,x,method,*,rho=0.003,cost_factor=1.0,collect=False,metadata=True):
        """Return the output and its accounting; metadata=False returns an empty dictionary."""
        m,k=x.shape; n=self.w.shape[0]
        meta={'method':method,'shape':[m,k,n],'selection_policy':'none',
              'bf16_equivalent_patch_value_bytes':0,'index_bytes':0,'correction_flops':0,
              'weight_quantization_reused':True} if metadata else {}
        if method=='bf16':
            return F.linear(x,self.w),meta
        if method=='te':
            return self.gemm(self.quant(x)),meta
        mask=normal_mask(x,rho)
        sar_nnz = int(mask.sum()) if metadata or method != 'sar' else None
        if metadata:
            meta.update(sar_target_nnz=sar_nnz,sar_target_density=sar_nnz/x.numel())
        if method in ('sar','occ','occ_same_mask_removal'):
            if method=='sar':
                dense=x.masked_fill(mask,0)
                residual=x.float().masked_fill(~mask,0)
                meta['selection_policy']='mean_centered_normal_reference'
            else:
                dense,residual,bounds=occ_split(x,sar_nnz,bounds=metadata)
                meta.update(bounds)
                meta['selection_policy']='symmetric_empirical_quantile_tails'
                if method=='occ_same_mask_removal':
                    selected=residual.ne(0)
                    dense=x.masked_fill(selected,0)
                    residual=x.float().masked_fill(~selected,0)
            if self._weight_bf16 is not None and self._sparse_weight_t is None:
                self._sparse_weight_t = self.w.float().T.contiguous()
            base = self.gemm(self.quant(dense))
            correction, nnz = _sparse_product(residual, self.w, self._sparse_weight_t)
            out = base + correction
            if not metadata:
                return out, {}
            meta.update(nnz=nnz,density=nnz/x.numel(),
                        density_difference_from_sar=(nnz-sar_nnz)/x.numel(),
                        bf16_equivalent_patch_value_bytes=nnz*2,index_bytes=nnz*16,
                        correction_flops=2*n*nnz,
                        residual_math_dtype='float32 from BF16 operands',
                        sparse_reference_index_layout='int64 COO, two coordinates',
                        reference_payload_bytes=nnz*(4+16))
            return out,meta
        if not method.startswith('hcp_'):
            raise ValueError(method)
        qx=self.quant(x)
        variant=('alg1_linear' if 'alg1' in method else 'o2_plus' if 'o2_plus' in method else 'o2_minus' if 'o2' in method else 'full')
        terms=1 if variant.startswith('o2_') else 2
        channels=min(k,max(0,int(round(sar_nnz/(m*terms)*cost_factor))))
        if method.endswith('_dynamic'):
            ranking=self._rank(x,qx)
            policy='current_input_residual_l1'
        else:
            assert self.cached_ranking is not None,'Missing disjoint calibration'
            ranking=self.cached_ranking;policy='disjoint_document_cached_residual_l1'
        idx=ranking[:channels]
        out=self.gemm(qx)+hcp_correction(x,self.w,qx,self.wq,idx,variant)
        if not metadata:
            return out, {}
        meta.update(selection_policy=policy,channels=channels,
                    activation_patch_density=channels/k,
                    weight_patch_density=channels/k,
                    bf16_equivalent_patch_value_bytes=2*channels*(m+n),index_bytes=channels*8,
                    correction_flops=terms*2*m*n*channels,
                    cost_factor=cost_factor,variant=variant,
                    reference_patch_dtype='float32',
                    reference_selected_operand_bytes=8*channels*(m+n),
                    matched_budget='correction arithmetic only; excludes scoring/dequantization/traffic')
        return out,meta


def rmsnorm(x,w,eps=1e-5):
    f=x.float()
    return (f*torch.rsqrt(f.square().mean(-1,keepdim=True)+eps)).to(x.dtype)*w


def rope(q,k,base=10000):
    # q,k: B,H,S,D. Megatron non-interleaved rotary layout.
    s,d=q.shape[-2:]
    inv=1.0/(base**(torch.arange(0,d,2,device=q.device,dtype=torch.float32)/d))
    phase=torch.outer(torch.arange(s,device=q.device,dtype=torch.float32),inv)
    phase=torch.cat((phase,phase),-1)
    cos,sin=phase.cos().to(q.dtype),phase.sin().to(q.dtype)
    def rotate(x):return torch.cat((-x[...,d//2:],x[...,:d//2]),-1)
    return q*cos+rotate(q)*sin,k*cos+rotate(k)*sin


def block_forward(x,weights,linear=None,*,capture=False,protect_v=False,capture_device="cpu",bf16_fc2=False):
    """Optionally return captured projection inputs and a BF16-FC2 counterfactual in the result dictionary."""
    b,s,h=x.shape
    heads=h//128
    captures={}
    def apply(name,value):
        flat=value.reshape(-1,value.shape[-1]).contiguous()
        if capture:captures[name]=flat.detach().to(capture_device)
        out=(F.linear(flat,weights[name]) if linear is None else linear(name,flat))
        return out.to(torch.bfloat16).reshape(b,s,-1)
    norm=rmsnorm(x,weights['norm1'])
    qkv=apply('qkv',norm).view(b,s,heads,3,128)
    if protect_v:
        # Fused Megatron QKV layout is [head, Q/K/V, head_dim].
        wv=weights['qkv'].view(heads,3,128,h)[:,2].reshape(h,h).contiguous()
        qkv=qkv.clone()
        qkv[:,:,:,2,:]=F.linear(norm,wv).view(b,s,heads,128)
    q,k,v=(qkv[:,:,:,i,:].transpose(1,2) for i in range(3))
    q,k=rope(q,k)
    attn=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.0)
    attn=attn.transpose(1,2).contiguous().reshape(b,s,h)
    hidden=x+apply('proj',attn)
    mlp_input=rmsnorm(hidden,weights['norm2'])
    gate,up=apply('fc1',mlp_input).chunk(2,-1)
    # Megatron's nonfused SwiGLU: activation and multiplication in BF16.
    mlp=F.silu(gate)*up
    out=hidden+apply('fc2',mlp)
    if bf16_fc2:
        # The BF16-FC2 control has the same input and residual as the TE arm.
        flat = mlp.reshape(-1, mlp.shape[-1]).contiguous()
        captures["bf16_fc2_output"] = hidden + F.linear(flat, weights["fc2"].contiguous()).bfloat16().reshape(b,s,-1)
    return out,captures


def layer_weights(state,layer,device):
    names={'qkv':'self_attention.linear_qkv.weight',
           'proj':'self_attention.linear_proj.weight',
           'fc1':'mlp.linear_fc1.weight','fc2':'mlp.linear_fc2.weight',
           'norm1':'self_attention.linear_qkv.layer_norm_weight',
           'norm2':'mlp.linear_fc1.layer_norm_weight'}
    return {name:state['decoder.layers.'+key][layer].to(device).contiguous()
            for name,key in names.items()}


def error_stats(out, reference, *, reference_norm=None):
    reference = reference.float()
    delta = out.float() - reference
    norm = reference.norm().clamp_min(1e-20) if reference_norm is None else reference_norm
    relative_l2, mse, max_abs = torch.stack((delta.norm() / norm, delta.square().mean(),
                                             delta.abs().max())).tolist()
    return {'relative_l2': relative_l2, 'mse': mse, 'max_abs': max_abs}
